# SPDX-FileCopyrightText: Copyright (c) 2026 Yifeng Wang
# SPDX-License-Identifier: Apache-2.0
"""Backend-free planning completeness extensions (DEPLOY-3, DEPLOY-6, DEPLOY-7, DEPLOY-9, DEPLOY-10).

This module extends ``simllm.deploy`` without modifying byte-locked
``simllm/deploy/estimator.py`` or ``simllm/deploy/frontier.py``, without
importing ``sglang``, and without moving runtime scheduling authority into
``simllm.deploy``.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import multiprocessing
import os
import pickle
import re
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

from simllm.calibration.batch_service_surface import interpolate_batch_service_ps
from simllm.calibration.canonical import canonical_sha256
from simllm.calibration.model_inventory import ModelKernelInventory
from simllm.compute import KernelSpec, RooflineProvider
from simllm.core._wire import _integer, _require_tuple, _string
from simllm.core.execution import CollectiveWork
from simllm.deploy.candidate import (
    PIPELINE_PARALLEL_UNPRICED,
    BudgetSpec,
    DeploymentCandidate,
    FabricSpec,
    ModelRef,
    PoolSpec,
    SlaSpec,
    WorkloadPoint,
    candidate_from_json,
    candidate_key,
    candidate_to_json,
    check_feasibility,
)
from simllm.deploy.estimator import (
    PICOSECONDS_PER_SECOND,
    EnvelopeSpec,
    EstimateStamp,
    EstimatorInputs,
    EvidenceClass,
    ModelWork,
    NamedTermEstimate,
    StepEstimate,
    TermEstimate,
    estimate_decode_step,
    estimate_prefill_request,
    estimate_stamp_to_json,
)
from simllm.deploy.frontier import (
    FRONTIER_RECORD_SCHEMA,
    CandidateFrontier,
    ExternalAnchor,
    FrontierPoint,
    FrontierRecord,
    PointClass,
    ScanInputs,
    frontier_record_from_json,
    frontier_record_to_json,
    scan,
)
from simllm.traffic.collective_latency import (
    CollectiveLatencyProfile,
    critical_collective_endpoint_bytes,
    resolve_collective_latency_profile,
)

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_FROZEN_PARTITIONS: Mapping[int, tuple[int, int]] = {
    8: (1, 0),
    16: (2, 1),
    72: (9, 8),
}
_FROZEN_ZERO_BYTE_WIDTHS: frozenset[int] = frozenset({2, 4, 8})

FROZEN_COMPARISON_TP_WIDTHS: tuple[int, ...] = (2, 4, 8)
FROZEN_COMPARISON_BATCH_LADDER: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    9,
    16,
    20,
    26,
    32,
    48,
    56,
    64,
    96,
    112,
    128,
)
FROZEN_COMPARISON_GPU_BUDGET = 32
FROZEN_COMPARISON_PROMPT_TOKENS = 4000
FROZEN_COMPARISON_OUTPUT_TOKENS = 500
FROZEN_COMPARISON_DECODE_CONTEXT_TOKENS = 4250
FROZEN_COMPARISON_TPOT_TARGET_PS = 10_000_000_000
FROZEN_COMPARISON_TTFT_TARGET_PS = 300_000_000_000
FROZEN_COMPARISON_INVENTORY_SHA256 = (
    "c8832ba8ba21e49517b6b74e89554c2abdb0d9e76530f647a7849f3f8448ec56"
)

FORBIDDEN_SGLANG_SCHEDULER_FIELDS: frozenset[str] = frozenset(
    {
        "schedule_policy",
        "chunked_prefill_size",
        "max_running_requests",
        "schedule_conservativeness",
        "disable_radix_cache",
        "radix_cache",
        "max_prefill_tokens",
        "enable_mixed_chunk",
        "enable_overlap_schedule",
        "disable_overlap_schedule",
    }
)

EXTERNAL_COMPARISON_ADAPTER_KINDS: frozenset[str] = frozenset(
    {
        "aiconfigurator-csv-v1",
        "vllm-benchmark-serving-json-v1",
        "sglang-bench-serving-jsonl-v1",
        "external-planner-csv-v1",
    }
)

_COMPARISON_ARM_STYLES: Mapping[str, Mapping[str, str]] = {
    "0.6": {"color": "#a8d46f", "label": "SimLLM ESTIMATE, e=0.6"},
    "0.8": {"color": "#5fad56", "label": "SimLLM ESTIMATE, e=0.8"},
    "1.0": {"color": "#1f7a3a", "label": "SimLLM ESTIMATE, e=1.0"},
}


def _require_bool(value: object, path: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{path}: expected a boolean")
    return value


def _require_positive_int(value: object, path: str) -> int:
    return _integer(value, path, minimum=1)


def _require_nonnegative_int(value: object, path: str) -> int:
    return _integer(value, path, nonnegative=True)


def _require_nonblank_str(value: object, path: str) -> str:
    text = _string(value, path)
    if not text.strip():
        raise ValueError(f"{path}: expected a nonblank string")
    return text


def _require_sha256(value: object, path: str) -> str:
    digest = _string(value, path)
    if _SHA256_RE.fullmatch(digest) is None:
        raise ValueError(f"{path}: expected 64 lowercase hexadecimal digits")
    return digest


def _canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ============================================================================
# DEPLOY-3: Strict DeploymentCandidate construction from SGLang configuration
# ============================================================================

_ALLOWED_SGLANG_ROLE_KEYS: frozenset[str] = frozenset(
    {
        "disaggregation_mode",
        "role",
        "workers",
        "engines",
        "tp_size",
        "pp_size",
        "ep_size",
        "dp_size",
        "device",
        "gpus_per_engine",
    }
)

_DISAGG_MODE_TO_ROLE: Mapping[str, str] = {
    "null": "combined",
    "combined": "combined",
    "prefill": "prefill",
    "decode": "decode",
}


def _reject_sglang_scheduler_fields(mapping: Mapping[str, Any], path: str) -> None:
    forbidden = sorted(set(mapping) & FORBIDDEN_SGLANG_SCHEDULER_FIELDS)
    if forbidden:
        raise ValueError(
            f"{path}: SGLang scheduler-authority fields {forbidden} are forbidden "
            "in simllm.deploy candidate construction"
        )


@dataclass(frozen=True, slots=True)
class SglangRoleServerConfig:
    """Declarative role-pool geometry extracted from SGLang server configuration."""

    disaggregation_mode: str = "null"
    workers: int = 1
    tp_size: int = 1
    pp_size: int = 1
    ep_size: int = 1
    dp_size: int = 1
    device: str = "h200"
    gpus_per_engine: int | None = None

    def __post_init__(self) -> None:
        mode = _require_nonblank_str(
            self.disaggregation_mode, "sglang_role.disaggregation_mode"
        )
        if mode not in _DISAGG_MODE_TO_ROLE:
            raise ValueError(
                f"sglang_role.disaggregation_mode: unsupported mode {mode!r}; "
                f"expected one of {sorted(_DISAGG_MODE_TO_ROLE)}"
            )
        for field_name in ("workers", "tp_size", "pp_size", "ep_size", "dp_size"):
            _require_positive_int(
                getattr(self, field_name),
                f"sglang_role.{field_name}",
            )
        _require_nonblank_str(self.device, "sglang_role.device")
        resolved_width = (
            self.tp_size * self.pp_size * self.dp_size
            if self.gpus_per_engine is None
            else _require_positive_int(
                self.gpus_per_engine, "sglang_role.gpus_per_engine"
            )
        )
        covers_dp = (
            resolved_width == self.tp_size * self.pp_size * self.dp_size
            and (self.tp_size * self.dp_size) % self.ep_size == 0
        )
        covers_ep = (
            self.dp_size == 1
            and resolved_width == self.tp_size * self.pp_size * self.ep_size
        )
        if not (covers_dp or covers_ep):
            raise ValueError(
                "sglang_role: parallel widths "
                f"(tp={self.tp_size}, pp={self.pp_size}, ep={self.ep_size}, dp={self.dp_size}) "
                f"do not cover gpus_per_engine ({resolved_width})"
            )

    @property
    def role(self) -> str:
        return _DISAGG_MODE_TO_ROLE[self.disaggregation_mode]

    @property
    def resolved_gpus_per_engine(self) -> int:
        if self.gpus_per_engine is not None:
            return self.gpus_per_engine
        return self.tp_size * self.pp_size * self.dp_size

    def to_pool_spec(self) -> PoolSpec:
        return PoolSpec(
            role=self.role,
            engines=self.workers,
            gpus_per_engine=self.resolved_gpus_per_engine,
            tensor_parallel=self.tp_size,
            pipeline_parallel=self.pp_size,
            expert_parallel=self.ep_size,
            data_parallel=self.dp_size,
            device=self.device,
        )

    @classmethod
    def from_mapping(
        cls, raw: Mapping[str, Any], path: str = "sglang_role"
    ) -> SglangRoleServerConfig:
        if not isinstance(raw, Mapping):
            raise TypeError(f"{path}: expected a mapping")
        _reject_sglang_scheduler_fields(raw, path)
        unknown = sorted(set(raw) - _ALLOWED_SGLANG_ROLE_KEYS)
        if unknown:
            raise ValueError(f"{path}: unsupported SGLang candidate fields {unknown}")
        if "disaggregation_mode" in raw and "role" in raw:
            raise ValueError(
                f"{path}: specify either disaggregation_mode or role, not both"
            )
        if "workers" in raw and "engines" in raw:
            raise ValueError(f"{path}: specify either workers or engines, not both")
        raw_mode = raw.get("disaggregation_mode", raw.get("role", "null"))
        mode = "null" if raw_mode is None else raw_mode
        workers = raw.get("workers", raw.get("engines", 1))
        return cls(
            disaggregation_mode=mode,
            workers=workers,
            tp_size=raw.get("tp_size", 1),
            pp_size=raw.get("pp_size", 1),
            ep_size=raw.get("ep_size", 1),
            dp_size=raw.get("dp_size", 1),
            device=raw.get("device", "h200"),
            gpus_per_engine=raw.get("gpus_per_engine"),
        )


@dataclass(frozen=True, slots=True)
class SglangCandidateBuildConfig:
    """Opt-in SGLang candidate builder configuration (identity off-path by default)."""

    enabled: bool = False
    candidate_id: str | None = None
    role_configs: tuple[SglangRoleServerConfig | Mapping[str, Any], ...] = ()
    fabric: FabricSpec | None = None
    workload: WorkloadPoint | None = None
    sla: SlaSpec | None = None
    budget: BudgetSpec | None = None
    extra_server_args: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "sglang_build.enabled")
        if self.extra_server_args is not None:
            if not isinstance(self.extra_server_args, Mapping):
                raise TypeError("sglang_build.extra_server_args: expected a mapping")
            _reject_sglang_scheduler_fields(
                self.extra_server_args, "sglang_build.extra_server_args"
            )
            if self.extra_server_args:
                unknown = sorted(self.extra_server_args)
                raise ValueError(
                    f"sglang_build.extra_server_args: unsupported fields {unknown}"
                )


def candidate_from_sglang_inventory(
    config: SglangCandidateBuildConfig,
    *,
    inventory: ModelKernelInventory | Mapping[str, Any] | None = None,
    expected_inventory_sha256: str | None = None,
    manual_candidate: DeploymentCandidate | None = None,
) -> DeploymentCandidate:
    """Construct a strict DeploymentCandidate from SGLang config + inventory evidence.

    When ``config.enabled`` is ``False``, returns ``manual_candidate`` unchanged.
    """

    if not isinstance(config, SglangCandidateBuildConfig):
        raise TypeError("config: expected SglangCandidateBuildConfig")
    config.__post_init__()

    if not config.enabled:
        if not isinstance(manual_candidate, DeploymentCandidate):
            raise ValueError(
                "manual_candidate: required when SglangCandidateBuildConfig.enabled is False"
            )
        manual_candidate.__post_init__()
        return manual_candidate

    if inventory is None:
        raise ValueError(
            "inventory: required when SglangCandidateBuildConfig.enabled is True"
        )
    if isinstance(inventory, ModelKernelInventory):
        parsed_inventory = inventory
    elif isinstance(inventory, Mapping):
        parsed_inventory = ModelKernelInventory.from_obj(inventory)
    else:
        raise TypeError("inventory: expected ModelKernelInventory or Mapping")

    if parsed_inventory.framework.framework_id != "sglang":
        raise ValueError(
            "inventory.framework: expected framework_id 'sglang', got "
            f"{parsed_inventory.framework.framework_id!r}"
        )

    computed_sha256 = canonical_sha256(parsed_inventory.to_obj())
    if expected_inventory_sha256 is not None:
        pinned = _require_sha256(
            expected_inventory_sha256, "expected_inventory_sha256"
        )
        if computed_sha256 != pinned:
            raise ValueError(
                f"inventory canonical SHA-256 {computed_sha256} disagrees with "
                f"expected_inventory_sha256 {pinned}"
            )

    candidate_id = _require_nonblank_str(
        config.candidate_id, "sglang_build.candidate_id"
    )
    roles_tuple = _require_tuple(config.role_configs, "sglang_build.role_configs")
    if not roles_tuple:
        raise ValueError("sglang_build.role_configs: must contain at least one role")
    pools: list[PoolSpec] = []
    for idx, item in enumerate(roles_tuple):
        if isinstance(item, SglangRoleServerConfig):
            item.__post_init__()
            role_cfg = item
        elif isinstance(item, Mapping):
            role_cfg = SglangRoleServerConfig.from_mapping(
                item, f"sglang_build.role_configs[{idx}]"
            )
        else:
            raise TypeError(
                f"sglang_build.role_configs[{idx}]: expected SglangRoleServerConfig or Mapping"
            )
        pools.append(role_cfg.to_pool_spec())

    if not isinstance(config.fabric, FabricSpec):
        raise TypeError("sglang_build.fabric: expected FabricSpec")
    if not isinstance(config.workload, WorkloadPoint):
        raise TypeError("sglang_build.workload: expected WorkloadPoint")
    if not isinstance(config.sla, SlaSpec):
        raise TypeError("sglang_build.sla: expected SlaSpec")
    if not isinstance(config.budget, BudgetSpec):
        raise TypeError("sglang_build.budget: expected BudgetSpec")

    built = DeploymentCandidate(
        candidate_id=candidate_id,
        model=ModelRef(
            framework="sglang",
            model_id=parsed_inventory.model.name,
            inventory_sha256=computed_sha256,
        ),
        pools=tuple(pools),
        fabric=config.fabric,
        workload=config.workload,
        sla=config.sla,
        budget=config.budget,
    )
    return candidate_from_json(candidate_to_json(built))


# ============================================================================
# DEPLOY-6 & DEPLOY-9 shared partition + collective profile pricing helpers
# ============================================================================


@dataclass(frozen=True, slots=True)
class DeclaredBytePartition:
    """Caller-declared, source-stamped network byte partition for one engine width."""

    denominator: int
    fan_in: int
    source: str
    evidence: EvidenceClass = EvidenceClass.DECLARED

    def __post_init__(self) -> None:
        denom = _require_positive_int(self.denominator, "byte_partition.denominator")
        fan = _require_nonnegative_int(self.fan_in, "byte_partition.fan_in")
        if (denom == 1) != (fan == 0):
            raise ValueError(
                "byte_partition: denominator == 1 must coincide with fan_in == 0"
            )
        _require_nonblank_str(self.source, "byte_partition.source")
        if not isinstance(self.evidence, EvidenceClass) or self.evidence not in {
            EvidenceClass.DECLARED,
            EvidenceClass.MEASURED,
        }:
            raise ValueError(
                "byte_partition.evidence: expected EvidenceClass.DECLARED or MEASURED"
            )


@dataclass(frozen=True, slots=True)
class CollectiveProfilePricingConfig:
    """Wave P-2 connection of an analytical CollectiveLatencyProfile to deploy pricing."""

    enabled: bool = False
    profile: CollectiveLatencyProfile | str | None = None
    collectives_per_step: int = 1
    collective: str = "all-reduce"
    algorithm_hint: str = "ring"
    gpus_per_node: int = 8
    byte_partitions: Mapping[int, DeclaredBytePartition] | None = None

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "collective_pricing.enabled")
        _require_positive_int(
            self.collectives_per_step, "collective_pricing.collectives_per_step"
        )
        _require_nonblank_str(self.collective, "collective_pricing.collective")
        _require_nonblank_str(
            self.algorithm_hint, "collective_pricing.algorithm_hint"
        )
        _require_positive_int(self.gpus_per_node, "collective_pricing.gpus_per_node")
        if self.byte_partitions is not None:
            if not isinstance(self.byte_partitions, Mapping):
                raise TypeError(
                    "collective_pricing.byte_partitions: expected a mapping"
                )
            for width, part in self.byte_partitions.items():
                _require_positive_int(width, "collective_pricing.byte_partitions key")
                if not isinstance(part, DeclaredBytePartition):
                    raise TypeError(
                        f"collective_pricing.byte_partitions[{width}]: "
                        "expected DeclaredBytePartition"
                    )
                part.__post_init__()
        if self.enabled and self.profile is None:
            raise ValueError(
                "collective_pricing.profile: required when collective_pricing.enabled is True"
            )


def _service_pool(candidate: DeploymentCandidate, role: str) -> PoolSpec:
    explicit = [pool for pool in candidate.pools if pool.role == role]
    combined = [pool for pool in candidate.pools if pool.role == "combined"]
    if explicit and combined:
        raise ValueError(
            f"candidate.pools: {role} service is ambiguous between explicit and combined pools"
        )
    selected = explicit or combined
    if not selected:
        raise ValueError(
            f"candidate.pools: no {role!r} or 'combined' pool is available"
        )
    return selected[0]


def _compute_kernel_floor(
    candidate: DeploymentCandidate,
    pool: PoolSpec,
    batch_per_gpu: int,
    inputs: EstimatorInputs,
) -> TermEstimate:
    work = inputs.model_work
    if work.inventory_sha256 != candidate.model.inventory_sha256:
        raise ValueError(
            "inputs.model_work: inventory_sha256 does not match candidate.model"
        )
    envelope = inputs.envelopes.get(pool.device)
    if envelope is None:
        raise ValueError(
            f"inputs.envelopes: missing sourced envelope for device {pool.device!r}"
        )
    flops = work.flops_per_batch_item * batch_per_gpu
    logical_hbm_bytes = (
        work.static_logical_hbm_bytes
        + work.dynamic_hbm_bytes_per_batch_item * batch_per_gpu
    )
    provider = RooflineProvider(efficiency=float(envelope.efficiency))
    estimate = provider.estimate(
        KernelSpec(
            name=work.kernel_name,
            flops=flops,
            bytes_moved=logical_hbm_bytes,
            config=(("batch_per_gpu", batch_per_gpu),),
        ),
        envelope.gpu_spec(),
    )
    return TermEstimate(
        duration_ps=estimate.duration_ps,
        evidence=EvidenceClass.ROOFLINE,
        source=f"{work.source} sha256:{work.inventory_sha256}; {envelope.source}",
    )


def _compute_surface_term(
    inputs: EstimatorInputs, batch_per_gpu: int
) -> TermEstimate | None:
    points = inputs.surfaces
    if points is None:
        return None
    duration = interpolate_batch_service_ps(points, batch_per_gpu)
    if inputs.surface_evidence is EvidenceClass.DECLARED:
        assert inputs.surface_source is not None
        source = inputs.surface_source
    else:
        ordered = tuple(sorted(points, key=lambda point: point.batch_size))
        exact = [point for point in ordered if point.batch_size == batch_per_gpu]
        if exact:
            selected = exact
        else:
            lower = max(
                (point for point in ordered if point.batch_size < batch_per_gpu),
                key=lambda point: point.batch_size,
            )
            upper = min(
                (point for point in ordered if point.batch_size > batch_per_gpu),
                key=lambda point: point.batch_size,
            )
            selected = [lower, upper]
        entry_keys = ",".join(point.entry_key_sha256 for point in selected)
        prefix = f"{inputs.surface_source}; " if inputs.surface_source else ""
        source = f"{prefix}batch-service-entry-key-sha256:{entry_keys}"
    assert inputs.surface_evidence is not None
    return TermEstimate(
        duration_ps=duration,
        evidence=inputs.surface_evidence,
        source=source,
    )


def _partition_with_declared(
    width: int,
    total_bytes: int,
    declared_partitions: Mapping[int, DeclaredBytePartition] | None,
) -> tuple[int, tuple[int, ...], str, EvidenceClass]:
    if declared_partitions is not None and width in declared_partitions:
        part = declared_partitions[width]
        if total_bytes == 0:
            return 0, (), part.source, part.evidence
        local = total_bytes // part.denominator
        remote = total_bytes - local
        if part.fan_in == 0:
            return local, (), part.source, part.evidence
        quotient, remainder = divmod(remote, part.fan_in)
        flows = tuple(quotient + (i < remainder) for i in range(part.fan_in))
        if any(f <= 0 for f in flows):
            raise ValueError(
                f"byte_partitions[{width}]: total_bytes {total_bytes} produced an empty remote flow"
            )
        return local, flows, part.source, part.evidence

    if total_bytes == 0 and width in _FROZEN_ZERO_BYTE_WIDTHS:
        return 0, (), "frozen-zero-collective-partition", EvidenceClass.DECLARED
    shape = _FROZEN_PARTITIONS.get(width)
    if shape is None:
        raise ValueError(
            f"pool.gpus_per_engine: no byte-partition source for width {width}"
        )
    denom, fan_in = shape
    if fan_in > 0 and total_bytes == 0:
        raise ValueError(
            f"model_work: zero collective bytes have no partition source at width {width}"
        )
    local = total_bytes // denom
    remote = total_bytes - local
    if fan_in == 0:
        return local, (), "frozen-core62-partition", EvidenceClass.DECLARED
    quotient, remainder = divmod(remote, fan_in)
    flows = tuple(quotient + (i < remainder) for i in range(fan_in))
    return local, flows, "frozen-core62-partition", EvidenceClass.DECLARED


def estimate_decode_step_with_collective_profile(
    candidate: DeploymentCandidate,
    batch_per_gpu: int,
    inputs: EstimatorInputs,
    profile_config: CollectiveProfilePricingConfig | None = None,
    *,
    declared_byte_partitions: Mapping[int, DeclaredBytePartition] | None = None,
) -> StepEstimate:
    """Price one decode step with an optional Wave P-2 CollectiveLatencyProfile."""

    if profile_config is not None:
        if not isinstance(profile_config, CollectiveProfilePricingConfig):
            raise TypeError(
                "profile_config: expected CollectiveProfilePricingConfig or None"
            )
        profile_config.__post_init__()

    if (
        (profile_config is None or not profile_config.enabled)
        and declared_byte_partitions is None
    ):
        return estimate_decode_step(candidate, batch_per_gpu, inputs)

    if not isinstance(candidate, DeploymentCandidate):
        raise TypeError("candidate: expected DeploymentCandidate")
    candidate.__post_init__()
    batch = _require_positive_int(batch_per_gpu, "batch_per_gpu")
    if not isinstance(inputs, EstimatorInputs):
        raise TypeError("inputs: expected EstimatorInputs")
    inputs.__post_init__()
    pool = _service_pool(candidate, "decode")
    if pool.pipeline_parallel > 1:
        raise ValueError(
            "candidate: the decode pool declares pipeline_parallel > 1, which "
            f"this rung cannot price ({PIPELINE_PARALLEL_UNPRICED!r})"
        )

    batch_service = _compute_surface_term(inputs, batch)
    kernel = (
        batch_service
        if inputs.surface_evidence is EvidenceClass.MEASURED_EXTERNAL
        and batch_service is not None
        else _compute_kernel_floor(candidate, pool, batch, inputs)
    )
    key = candidate_key(candidate)
    total_collective_bytes = (
        batch * inputs.model_work.logical_collective_bytes_per_gpu_per_batch_item
    )

    extra_terms: list[NamedTermEstimate] = []
    if profile_config is None or not profile_config.enabled:
        local_bytes, flows, part_source, part_ev = _partition_with_declared(
            pool.gpus_per_engine, total_collective_bytes, declared_byte_partitions
        )
        max_flow = max(flows, default=0)
        ideal_fabric_ps = (
            max_flow
            * 8
            * PICOSECONDS_PER_SECOND
            // candidate.fabric.inter_node_bits_per_second
        )
        ideal_intra_ps = (
            local_bytes
            * PICOSECONDS_PER_SECOND
            // candidate.fabric.intra_node_bytes_per_second
        )
        fabric_term = TermEstimate(
            duration_ps=ideal_fabric_ps,
            evidence=part_ev,
            source=f"candidate:{key}:fabric.inter_node_bits_per_second;{part_source}",
        )
        intra_term = TermEstimate(
            duration_ps=ideal_intra_ps,
            evidence=part_ev,
            source=f"candidate:{key}:fabric.intra_node_bytes_per_second;{part_source}",
        )
    else:
        resolved = resolve_collective_latency_profile(profile_config.profile)
        if resolved is None:
            raise ValueError(
                "profile_config.profile: resolved to None while enabled=True"
            )
        provenance = resolved.require_provenance()
        width = pool.gpus_per_engine
        if width < 2:
            raise ValueError(
                f"profile_config: collective profile requires participant width >= 2, got {width}"
            )
        if total_collective_bytes <= 0:
            raise ValueError(
                "profile_config: positive logical_collective_bytes_per_gpu_per_batch_item "
                "required when CollectiveProfilePricingConfig is enabled"
            )
        if total_collective_bytes % profile_config.collectives_per_step != 0:
            raise ValueError(
                f"total collective bytes {total_collective_bytes} is not divisible by "
                f"collectives_per_step {profile_config.collectives_per_step}"
            )
        per_collective_payload = (
            total_collective_bytes // profile_config.collectives_per_step
        )
        work = CollectiveWork(
            collective=profile_config.collective,
            ranks=tuple(range(width)),
            payload_bytes=per_collective_payload,
            algorithm_hint=profile_config.algorithm_hint,
        )
        endpoint_bytes = critical_collective_endpoint_bytes(work)
        crosses_fabric = width > profile_config.gpus_per_node

        pou_ev = resolved.collective_evidence_class(
            profile_config.collective,
            profile_config.algorithm_hint,
            crosses_fabric=crosses_fabric,
        )
        pou_note = resolved.collective_evidence_note(
            profile_config.collective,
            profile_config.algorithm_hint,
            crosses_fabric=crosses_fabric,
        )
        prof_evidence = (
            EvidenceClass.MEASURED
            if pou_ev == "calibrated"
            else EvidenceClass.DECLARED
        )
        prof_source = (
            f"collective_profile:{resolved.profile_id};evidence:{pou_ev};"
            f"source:{provenance.source};locator:{provenance.locator}"
            + (f";note:{pou_note}" if pou_note else "")
        )

        merged_partitions = (
            profile_config.byte_partitions
            if profile_config.byte_partitions is not None
            else declared_byte_partitions
        )

        if not crosses_fabric:
            per_fixed_ps = resolved.base_latency_ps(width)
            per_ser_ps = resolved.endpoint_serialization_ps(width, endpoint_bytes)
            fixed_total_ps = profile_config.collectives_per_step * per_fixed_ps
            ser_total_ps = profile_config.collectives_per_step * per_ser_ps
            profile_total_ps = fixed_total_ps + ser_total_ps
            ideal_intra_ps = (
                total_collective_bytes
                * PICOSECONDS_PER_SECOND
                // candidate.fabric.intra_node_bytes_per_second
            )
            fabric_term = TermEstimate(
                duration_ps=0,
                evidence=EvidenceClass.DECLARED,
                source=f"candidate:{key}:intra-node-only-collective",
            )
            intra_term = TermEstimate(
                duration_ps=max(ideal_intra_ps, profile_total_ps),
                evidence=prof_evidence,
                source=prof_source,
            )
        else:
            per_fixed_ps = resolved.realized_fixed_cost_ps(width, crosses_fabric=True)
            per_ser_ps = resolved.endpoint_serialization_ps(width, endpoint_bytes)
            fixed_total_ps = profile_config.collectives_per_step * per_fixed_ps
            ser_total_ps = profile_config.collectives_per_step * per_ser_ps
            profile_total_ps = fixed_total_ps + ser_total_ps
            if (
                merged_partitions is not None and width in merged_partitions
            ) or width in _FROZEN_PARTITIONS:
                local_bytes, flows, _, _ = _partition_with_declared(
                    width, total_collective_bytes, merged_partitions
                )
                max_flow = max(flows, default=0)
            elif profile_config.gpus_per_node == 1:
                local_bytes = 0
                remote_peers = width - 1
                q, r = divmod(total_collective_bytes, remote_peers)
                max_flow = q + (1 if r > 0 else 0)
            else:
                raise ValueError(
                    f"profile_config: multi-node width {width} with gpus_per_node "
                    f"{profile_config.gpus_per_node} requires an explicit byte_partitions entry"
                )
            ideal_fabric_ps = (
                max_flow
                * 8
                * PICOSECONDS_PER_SECOND
                // candidate.fabric.inter_node_bits_per_second
            )
            ideal_intra_ps = (
                local_bytes
                * PICOSECONDS_PER_SECOND
                // candidate.fabric.intra_node_bytes_per_second
            )
            fabric_term = TermEstimate(
                duration_ps=max(ideal_fabric_ps, profile_total_ps),
                evidence=prof_evidence,
                source=prof_source,
            )
            intra_term = TermEstimate(
                duration_ps=ideal_intra_ps,
                evidence=EvidenceClass.DECLARED,
                source=f"candidate:{key}:fabric.intra_node_bytes_per_second",
            )

        extra_terms.extend(
            (
                NamedTermEstimate(
                    "collective_profile_fixed",
                    TermEstimate(fixed_total_ps, prof_evidence, prof_source),
                ),
                NamedTermEstimate(
                    "collective_profile_serialization",
                    TermEstimate(ser_total_ps, prof_evidence, prof_source),
                ),
            )
        )

    named_terms: list[NamedTermEstimate] = [
        NamedTermEstimate("kernel_floor", kernel),
        NamedTermEstimate("fabric_floor", fabric_term),
        NamedTermEstimate("intra_floor", intra_term),
    ]
    fabric_excess = 0
    intra_excess = 0
    if inputs.sim_derived is not None:
        fabric_excess = inputs.sim_derived.fabric_excess_ps
        intra_excess = inputs.sim_derived.intra_excess_ps
        named_terms.extend(
            (
                NamedTermEstimate(
                    "fabric_excess",
                    TermEstimate(
                        fabric_excess,
                        EvidenceClass.SIM_DERIVED,
                        inputs.sim_derived.source,
                    ),
                ),
                NamedTermEstimate(
                    "intra_excess",
                    TermEstimate(
                        intra_excess,
                        EvidenceClass.SIM_DERIVED,
                        inputs.sim_derived.source,
                    ),
                ),
            )
        )
    if (
        batch_service is not None
        and inputs.surface_evidence is not EvidenceClass.MEASURED_EXTERNAL
    ):
        named_terms.append(NamedTermEstimate("batch_service", batch_service))
    named_terms.extend(extra_terms)

    analytical = max(
        kernel.duration_ps, fabric_term.duration_ps, intra_term.duration_ps
    )
    step_ps = max(
        kernel.duration_ps,
        fabric_term.duration_ps + fabric_excess,
        intra_term.duration_ps + intra_excess,
    )
    stamp = EstimateStamp(candidate_key=key, terms=tuple(named_terms))
    return StepEstimate(
        kernel_floor=kernel,
        fabric_floor=fabric_term,
        intra_floor=intra_term,
        fabric_excess_ps=fabric_excess,
        intra_excess_ps=intra_excess,
        analytical_step_ps=analytical,
        step_ps=step_ps,
        stamp=stamp,
        batch_service=batch_service,
    )


def scan_with_collective_profile(
    candidates: Iterable[DeploymentCandidate],
    batches: Iterable[int],
    inputs: ScanInputs,
    profile_config: CollectiveProfilePricingConfig | None = None,
    *,
    declared_byte_partitions: Mapping[int, DeclaredBytePartition] | None = None,
) -> FrontierRecord:
    """Scan candidates with optional CollectiveLatencyProfile pricing."""

    if (
        (profile_config is None or not profile_config.enabled)
        and declared_byte_partitions is None
    ):
        return scan(candidates, batches, inputs)

    candidate_values = tuple(candidates)
    batch_values = tuple(batches)
    if not candidate_values:
        raise ValueError("candidates: must not be empty")
    if not batch_values:
        raise ValueError("batches: must not be empty")
    if not isinstance(inputs, ScanInputs):
        raise TypeError("inputs: expected ScanInputs")
    inputs.__post_init__()

    ids: list[str] = []
    for index, cand in enumerate(candidate_values):
        if not isinstance(cand, DeploymentCandidate):
            raise TypeError(f"candidates[{index}]: expected DeploymentCandidate")
        cand.__post_init__()
        ids.append(cand.candidate_id)
    if len(ids) != len(set(ids)):
        raise ValueError("candidates: contains duplicate candidate ids")
    for index, batch in enumerate(batch_values):
        _require_positive_int(batch, f"batches[{index}]")

    frontiers: list[CandidateFrontier] = []
    for cand in candidate_values:
        key = candidate_key(cand)
        feasibility = check_feasibility(
            cand,
            static_rank_bytes_per_pool=inputs.resolve_static_rank_bytes(cand),
            device_hbm_capacity_bytes=inputs.device_hbm_capacity_bytes,
        )
        points: list[FrontierPoint] = []
        if feasibility.accepted:
            for batch in batch_values:
                est = estimate_decode_step_with_collective_profile(
                    cand,
                    batch,
                    inputs.resolve_estimator(cand, batch),
                    profile_config,
                    declared_byte_partitions=declared_byte_partitions,
                )
                point_class = (
                    PointClass.SIMULATED
                    if est.stamp.consumes_sim_derived
                    else PointClass.ESTIMATE
                )
                x_val = Fraction(PICOSECONDS_PER_SECOND, est.step_ps)
                points.append(
                    FrontierPoint(
                        candidate_key=key,
                        configuration_id=cand.candidate_id,
                        batch_per_gpu=batch,
                        x_tokens_per_second_per_request=x_val,
                        y_tokens_per_second_per_gpu=batch * x_val,
                        point_class=point_class,
                        step_ps=est.step_ps,
                        stamp=est.stamp,
                    )
                )
        frontiers.append(
            CandidateFrontier(
                candidate_key=key,
                configuration_id=cand.candidate_id,
                configuration_label=inputs.configuration_label(cand),
                accepted=feasibility.accepted,
                rejection_reasons=feasibility.reasons,
                points=tuple(points),
            )
        )
    return FrontierRecord(candidates=tuple(frontiers), anchors=inputs.anchors)


# ============================================================================
# DEPLOY-7: Optional deterministic multiprocess scan runner
# ============================================================================


@dataclass(frozen=True, slots=True)
class MultiprocessScanConfig:
    """Wave P-2 optional parallel scan configuration (single-process off-path default)."""

    enabled: bool = False
    max_workers: int = 1
    chunk_size: int = 32
    start_method: str = "spawn"

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "multiprocess_scan.enabled")
        _require_positive_int(self.max_workers, "multiprocess_scan.max_workers")
        _require_positive_int(self.chunk_size, "multiprocess_scan.chunk_size")
        method = _require_nonblank_str(
            self.start_method, "multiprocess_scan.start_method"
        )
        supported = multiprocessing.get_all_start_methods()
        if method not in supported:
            raise ValueError(
                f"multiprocess_scan.start_method: unsupported start method {method!r}; "
                f"available methods are {supported}"
            )


def _price_candidate_chunk_worker(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Top-level picklable worker executing candidate feasibility and batch pricing."""

    batches: tuple[int, ...] = payload["batches"]
    device_hbm: Mapping[str, int] = payload["device_hbm_capacity_bytes"]
    profile_config: CollectiveProfilePricingConfig | None = payload["profile_config"]
    declared_partitions: Mapping[int, DeclaredBytePartition] | None = payload[
        "declared_byte_partitions"
    ]
    shared_estimator_source = payload["shared_estimator_source"]
    items: list[dict[str, Any]] = payload["items"]

    chunk_frontiers: list[CandidateFrontier] = []
    for item in items:
        cand = candidate_from_json(item["candidate_json"])
        key = candidate_key(cand)
        feasibility = check_feasibility(
            cand,
            static_rank_bytes_per_pool=item["static_rank_bytes"],
            device_hbm_capacity_bytes=device_hbm,
        )
        points: list[FrontierPoint] = []
        if feasibility.accepted:
            per_batch_map: dict[int, EstimatorInputs] | None = item["per_batch_inputs"]
            for batch in batches:
                if per_batch_map is not None:
                    est_inputs = per_batch_map[batch]
                elif callable(shared_estimator_source):
                    est_inputs = shared_estimator_source(cand, batch)
                else:
                    est_inputs = shared_estimator_source
                est = estimate_decode_step_with_collective_profile(
                    cand,
                    batch,
                    est_inputs,
                    profile_config,
                    declared_byte_partitions=declared_partitions,
                )
                point_class = (
                    PointClass.SIMULATED
                    if est.stamp.consumes_sim_derived
                    else PointClass.ESTIMATE
                )
                x_val = Fraction(PICOSECONDS_PER_SECOND, est.step_ps)
                points.append(
                    FrontierPoint(
                        candidate_key=key,
                        configuration_id=cand.candidate_id,
                        batch_per_gpu=batch,
                        x_tokens_per_second_per_request=x_val,
                        y_tokens_per_second_per_gpu=batch * x_val,
                        point_class=point_class,
                        step_ps=est.step_ps,
                        stamp=est.stamp,
                    )
                )
        chunk_frontiers.append(
            CandidateFrontier(
                candidate_key=key,
                configuration_id=cand.candidate_id,
                configuration_label=item["configuration_label"],
                accepted=feasibility.accepted,
                rejection_reasons=feasibility.reasons,
                points=tuple(points),
            )
        )

    wire = frontier_record_to_json(FrontierRecord(candidates=tuple(chunk_frontiers)))
    return list(wire["candidates"])  # type: ignore[arg-type]


def scan_parallel(
    candidates: Iterable[DeploymentCandidate],
    batches: Iterable[int],
    inputs: ScanInputs,
    parallel_config: MultiprocessScanConfig | None = None,
    *,
    collective_profile_config: CollectiveProfilePricingConfig | None = None,
    declared_byte_partitions: Mapping[int, DeclaredBytePartition] | None = None,
) -> FrontierRecord:
    """Price candidates across an optional deterministic worker pool (DEPLOY-7)."""

    if parallel_config is not None:
        if not isinstance(parallel_config, MultiprocessScanConfig):
            raise TypeError("parallel_config: expected MultiprocessScanConfig or None")
        parallel_config.__post_init__()

    if parallel_config is None or not parallel_config.enabled:
        return scan_with_collective_profile(
            candidates,
            batches,
            inputs,
            collective_profile_config,
            declared_byte_partitions=declared_byte_partitions,
        )

    candidate_values = tuple(candidates)
    batch_values = tuple(batches)
    if not candidate_values:
        raise ValueError("candidates: must not be empty")
    if not batch_values:
        raise ValueError("batches: must not be empty")
    if not isinstance(inputs, ScanInputs):
        raise TypeError("inputs: expected ScanInputs")
    inputs.__post_init__()

    ids: list[str] = []
    for index, cand in enumerate(candidate_values):
        if not isinstance(cand, DeploymentCandidate):
            raise TypeError(f"candidates[{index}]: expected DeploymentCandidate")
        cand.__post_init__()
        ids.append(cand.candidate_id)
    if len(ids) != len(set(ids)):
        raise ValueError("candidates: contains duplicate candidate ids")
    for index, batch in enumerate(batch_values):
        _require_positive_int(batch, f"batches[{index}]")

    shared_picklable = True
    try:
        pickle.dumps(inputs.estimator_inputs)
    except (AttributeError, TypeError, pickle.PicklingError):
        shared_picklable = False

    serialized_items: list[dict[str, Any]] = []
    for cand in candidate_values:
        static_bytes = dict(inputs.resolve_static_rank_bytes(cand))
        per_batch_inputs: dict[int, EstimatorInputs] | None = None
        if not shared_picklable:
            per_batch_inputs = {
                batch: inputs.resolve_estimator(cand, batch) for batch in batch_values
            }
        serialized_items.append(
            {
                "candidate_json": candidate_to_json(cand),
                "static_rank_bytes": static_bytes,
                "configuration_label": inputs.configuration_label(cand),
                "per_batch_inputs": per_batch_inputs,
            }
        )

    chunk_size = parallel_config.chunk_size
    chunks: list[dict[str, Any]] = [
        {
            "batches": batch_values,
            "device_hbm_capacity_bytes": dict(inputs.device_hbm_capacity_bytes),
            "profile_config": collective_profile_config,
            "declared_byte_partitions": (
                None
                if declared_byte_partitions is None
                else dict(declared_byte_partitions)
            ),
            "shared_estimator_source": (
                inputs.estimator_inputs if shared_picklable else None
            ),
            "items": serialized_items[offset : offset + chunk_size],
        }
        for offset in range(0, len(serialized_items), chunk_size)
    ]

    mp_ctx = multiprocessing.get_context(parallel_config.start_method)
    ordered_candidate_dicts: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=parallel_config.max_workers,
        mp_context=mp_ctx,
    ) as executor:
        for chunk_result in executor.map(_price_candidate_chunk_worker, chunks):
            ordered_candidate_dicts.extend(chunk_result)

    anchor_wire = frontier_record_to_json(
        FrontierRecord(
            candidates=(
                frontier_record_from_json(
                    {
                        "schema": FRONTIER_RECORD_SCHEMA,
                        "candidates": [ordered_candidate_dicts[0]],
                        "anchors": [],
                    }
                ).candidates[0],
            ),
            anchors=inputs.anchors,
        )
    )["anchors"]
    return frontier_record_from_json(
        {
            "schema": FRONTIER_RECORD_SCHEMA,
            "candidates": ordered_candidate_dicts,
            "anchors": anchor_wire,
        }
    )


# ============================================================================
# DEPLOY-9: Generalized source-stamped deployment candidate enumeration
# ============================================================================


@dataclass(frozen=True, slots=True)
class DeclaredWidthFamily:
    """Caller-declared, source-stamped parallel-width family in deterministic order."""

    widths: tuple[int, ...]
    source: str
    evidence: EvidenceClass = EvidenceClass.DECLARED
    byte_partitions: Mapping[int, DeclaredBytePartition] | None = None

    def __post_init__(self) -> None:
        widths_tuple = _require_tuple(self.widths, "width_family.widths")
        if not widths_tuple:
            raise ValueError("width_family.widths: must not be empty")
        checked: list[int] = []
        for idx, width in enumerate(widths_tuple):
            checked.append(_require_positive_int(width, f"width_family.widths[{idx}]"))
        if len(checked) != len(set(checked)):
            raise ValueError("width_family.widths: contains duplicate widths")
        _require_nonblank_str(self.source, "width_family.source")
        if not isinstance(self.evidence, EvidenceClass):
            raise TypeError("width_family.evidence: expected EvidenceClass")
        if self.byte_partitions is not None:
            if not isinstance(self.byte_partitions, Mapping):
                raise TypeError("width_family.byte_partitions: expected a mapping")
            for w_key, part in self.byte_partitions.items():
                _require_positive_int(w_key, "width_family.byte_partitions key")
                if not isinstance(part, DeclaredBytePartition):
                    raise TypeError(
                        f"width_family.byte_partitions[{w_key}]: "
                        "expected DeclaredBytePartition"
                    )
                part.__post_init__()


@dataclass(frozen=True, slots=True)
class DeclaredBatchFamily:
    """Caller-declared, source-stamped decode batch ladder in deterministic order."""

    batches: tuple[int, ...]
    source: str
    evidence: EvidenceClass = EvidenceClass.DECLARED

    def __post_init__(self) -> None:
        batches_tuple = _require_tuple(self.batches, "batch_family.batches")
        if not batches_tuple:
            raise ValueError("batch_family.batches: must not be empty")
        checked: list[int] = []
        for idx, batch in enumerate(batches_tuple):
            checked.append(
                _require_positive_int(batch, f"batch_family.batches[{idx}]")
            )
        if len(checked) != len(set(checked)):
            raise ValueError("batch_family.batches: contains duplicate batch sizes")
        _require_nonblank_str(self.source, "batch_family.source")
        if not isinstance(self.evidence, EvidenceClass):
            raise TypeError("batch_family.evidence: expected EvidenceClass")


@dataclass(frozen=True, slots=True)
class GeneralizedEnumerationConfig:
    """DEPLOY-9 enumerator settings; enabled=False reproduces frontier_comparison_v1."""

    enabled: bool = False
    prefill_widths: DeclaredWidthFamily | None = None
    decode_widths: DeclaredWidthFamily | None = None
    combined_widths: DeclaredWidthFamily | None = None
    decode_batches: DeclaredBatchFamily | None = None
    pool_mode: str = "disaggregated"
    gpu_budget: int = FROZEN_COMPARISON_GPU_BUDGET
    max_nodes: int | None = None
    device: str = "h200"
    model: ModelRef | None = None
    fabric: FabricSpec | None = None
    workload: WorkloadPoint | None = None
    sla: SlaSpec | None = None

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enumeration.enabled")
        if self.pool_mode not in {"disaggregated", "combined", "both"}:
            raise ValueError(
                f"enumeration.pool_mode: unsupported mode {self.pool_mode!r}; "
                "expected 'disaggregated', 'combined', or 'both'"
            )
        _require_positive_int(self.gpu_budget, "enumeration.gpu_budget")
        if self.max_nodes is not None:
            _require_positive_int(self.max_nodes, "enumeration.max_nodes")
        _require_nonblank_str(self.device, "enumeration.device")
        if self.enabled:
            if self.decode_batches is None or not isinstance(
                self.decode_batches, DeclaredBatchFamily
            ):
                raise ValueError(
                    "enumeration.decode_batches: DeclaredBatchFamily required when enabled=True"
                )
            self.decode_batches.__post_init__()
            if self.pool_mode in {"disaggregated", "both"}:
                if not isinstance(self.prefill_widths, DeclaredWidthFamily):
                    raise ValueError(
                        "enumeration.prefill_widths: DeclaredWidthFamily required "
                        "for disaggregated enumeration"
                    )
                if not isinstance(self.decode_widths, DeclaredWidthFamily):
                    raise ValueError(
                        "enumeration.decode_widths: DeclaredWidthFamily required "
                        "for disaggregated enumeration"
                    )
                self.prefill_widths.__post_init__()
                self.decode_widths.__post_init__()
            if self.pool_mode in {"combined", "both"}:
                if not isinstance(self.combined_widths, DeclaredWidthFamily):
                    raise ValueError(
                        "enumeration.combined_widths: DeclaredWidthFamily required "
                        "for combined enumeration"
                    )
                self.combined_widths.__post_init__()


WorkLookup = (
    Mapping[tuple[str, int], ModelWork]
    | Callable[[str, int], ModelWork | None]
)


def _resolve_phase_work(
    work_lookup: WorkLookup, phase: str, width: int
) -> ModelWork:
    work = (
        work_lookup(phase, width)
        if callable(work_lookup)
        else work_lookup.get((phase, width))
    )
    if work is None or not isinstance(work, ModelWork):
        raise ValueError(
            f"enumeration: ModelWork is unavailable for phase={phase!r}, width={width}"
        )
    work.__post_init__()
    return work


def _verify_network_partition_available(
    width: int,
    work: ModelWork,
    width_family: DeclaredWidthFamily,
    collective_profile_config: CollectiveProfilePricingConfig | None,
) -> None:
    if collective_profile_config is not None and collective_profile_config.enabled:
        resolved = resolve_collective_latency_profile(collective_profile_config.profile)
        if (
            resolved is None
            or width not in resolved.supported_participant_counts
        ):
            raise ValueError(
                f"enumeration: collective profile does not cover width {width}"
            )
        return

    declared = width_family.byte_partitions
    if declared is not None and width in declared:
        return
    if work.logical_collective_bytes_per_gpu_per_batch_item == 0:
        if width in _FROZEN_ZERO_BYTE_WIDTHS or width == 8:
            return
        raise ValueError(
            f"enumeration: network byte partition is unavailable for zero-collective width {width}"
        )
    if width in _FROZEN_PARTITIONS:
        return
    raise ValueError(
        f"enumeration: network byte partition is unavailable for positive-collective width {width}"
    )


def _default_comparison_model() -> ModelRef:
    return ModelRef(
        framework="vllm",
        model_id="Qwen/Qwen3-32B-FP8",
        inventory_sha256=FROZEN_COMPARISON_INVENTORY_SHA256,
    )


def _default_comparison_fabric() -> FabricSpec:
    return FabricSpec(
        inter_node_bits_per_second=400_000_000_000,
        intra_node_bytes_per_second=900_000_000_000,
    )


def _default_comparison_workload() -> WorkloadPoint:
    return WorkloadPoint(
        arrival_rate_rps=None,
        prompt_tokens=FROZEN_COMPARISON_PROMPT_TOKENS,
        output_tokens=FROZEN_COMPARISON_OUTPUT_TOKENS,
        kv_context_tokens=FROZEN_COMPARISON_DECODE_CONTEXT_TOKENS,
    )


def _default_comparison_sla() -> SlaSpec:
    return SlaSpec(
        tpot_target_ps=FROZEN_COMPARISON_TPOT_TARGET_PS,
        ttft_target_ps=FROZEN_COMPARISON_TTFT_TARGET_PS,
    )


def enumerate_deployment_candidates(
    config: GeneralizedEnumerationConfig | None = None,
    *,
    work_lookup: WorkLookup | None = None,
    collective_profile_config: CollectiveProfilePricingConfig | None = None,
) -> tuple[tuple[DeploymentCandidate, int], ...]:
    """Enumerate (DeploymentCandidate, decode_batch) pairs in deterministic order."""

    cfg = GeneralizedEnumerationConfig() if config is None else config
    if not isinstance(cfg, GeneralizedEnumerationConfig):
        raise TypeError("config: expected GeneralizedEnumerationConfig or None")
    cfg.__post_init__()

    model = cfg.model or _default_comparison_model()
    fabric = cfg.fabric or _default_comparison_fabric()
    workload = cfg.workload or _default_comparison_workload()
    sla = cfg.sla or _default_comparison_sla()
    budget = BudgetSpec(max_gpus=cfg.gpu_budget, max_nodes=cfg.max_nodes)

    if not cfg.enabled:
        frozen_pairs: list[tuple[DeploymentCandidate, int]] = []
        for prefill_tp in FROZEN_COMPARISON_TP_WIDTHS:
            for decode_tp in FROZEN_COMPARISON_TP_WIDTHS:
                for prefill_workers in range(1, cfg.gpu_budget // prefill_tp + 1):
                    for decode_workers in range(1, cfg.gpu_budget // decode_tp + 1):
                        if (
                            prefill_tp * prefill_workers
                            + decode_tp * decode_workers
                            > cfg.gpu_budget
                        ):
                            continue
                        for batch in FROZEN_COMPARISON_BATCH_LADDER:
                            cid = (
                                f"p-tp{prefill_tp}-w{prefill_workers}-"
                                f"d-tp{decode_tp}-w{decode_workers}-b{batch}"
                            )
                            cand = DeploymentCandidate(
                                candidate_id=cid,
                                model=model,
                                pools=(
                                    PoolSpec(
                                        role="prefill",
                                        engines=prefill_workers,
                                        gpus_per_engine=prefill_tp,
                                        tensor_parallel=prefill_tp,
                                        pipeline_parallel=1,
                                        expert_parallel=1,
                                        data_parallel=1,
                                        device=cfg.device,
                                    ),
                                    PoolSpec(
                                        role="decode",
                                        engines=decode_workers,
                                        gpus_per_engine=decode_tp,
                                        tensor_parallel=decode_tp,
                                        pipeline_parallel=1,
                                        expert_parallel=1,
                                        data_parallel=1,
                                        device=cfg.device,
                                    ),
                                ),
                                fabric=fabric,
                                workload=workload,
                                sla=sla,
                                budget=budget,
                            )
                            frozen_pairs.append((cand, batch))
        return tuple(frozen_pairs)

    if work_lookup is None:
        raise ValueError(
            "work_lookup: required when GeneralizedEnumerationConfig.enabled is True"
        )
    assert cfg.decode_batches is not None
    batches = cfg.decode_batches.batches

    if cfg.pool_mode in {"disaggregated", "both"}:
        assert cfg.prefill_widths is not None and cfg.decode_widths is not None
        for p_tp in cfg.prefill_widths.widths:
            p_work = _resolve_phase_work(work_lookup, "prefill", p_tp)
            _verify_network_partition_available(
                p_tp, p_work, cfg.prefill_widths, collective_profile_config
            )
        for d_tp in cfg.decode_widths.widths:
            d_work = _resolve_phase_work(work_lookup, "decode", d_tp)
            _verify_network_partition_available(
                d_tp, d_work, cfg.decode_widths, collective_profile_config
            )

    if cfg.pool_mode in {"combined", "both"}:
        assert cfg.combined_widths is not None
        for c_tp in cfg.combined_widths.widths:
            p_work = _resolve_phase_work(work_lookup, "prefill", c_tp)
            d_work = _resolve_phase_work(work_lookup, "decode", c_tp)
            _verify_network_partition_available(
                c_tp, p_work, cfg.combined_widths, collective_profile_config
            )
            _verify_network_partition_available(
                c_tp, d_work, cfg.combined_widths, collective_profile_config
            )

    emitted: list[tuple[DeploymentCandidate, int]] = []
    if cfg.pool_mode in {"disaggregated", "both"}:
        assert cfg.prefill_widths is not None and cfg.decode_widths is not None
        for prefill_tp in cfg.prefill_widths.widths:
            for decode_tp in cfg.decode_widths.widths:
                for prefill_workers in range(1, cfg.gpu_budget // prefill_tp + 1):
                    for decode_workers in range(1, cfg.gpu_budget // decode_tp + 1):
                        if (
                            prefill_tp * prefill_workers
                            + decode_tp * decode_workers
                            > cfg.gpu_budget
                        ):
                            continue
                        for batch in batches:
                            cid = (
                                f"p-tp{prefill_tp}-w{prefill_workers}-"
                                f"d-tp{decode_tp}-w{decode_workers}-b{batch}"
                            )
                            cand = DeploymentCandidate(
                                candidate_id=cid,
                                model=model,
                                pools=(
                                    PoolSpec(
                                        role="prefill",
                                        engines=prefill_workers,
                                        gpus_per_engine=prefill_tp,
                                        tensor_parallel=prefill_tp,
                                        pipeline_parallel=1,
                                        expert_parallel=1,
                                        data_parallel=1,
                                        device=cfg.device,
                                    ),
                                    PoolSpec(
                                        role="decode",
                                        engines=decode_workers,
                                        gpus_per_engine=decode_tp,
                                        tensor_parallel=decode_tp,
                                        pipeline_parallel=1,
                                        expert_parallel=1,
                                        data_parallel=1,
                                        device=cfg.device,
                                    ),
                                ),
                                fabric=fabric,
                                workload=workload,
                                sla=sla,
                                budget=budget,
                            )
                            emitted.append((cand, batch))

    if cfg.pool_mode in {"combined", "both"}:
        assert cfg.combined_widths is not None
        for comb_tp in cfg.combined_widths.widths:
            for comb_workers in range(1, cfg.gpu_budget // comb_tp + 1):
                for batch in batches:
                    cid = f"c-tp{comb_tp}-w{comb_workers}-b{batch}"
                    cand = DeploymentCandidate(
                        candidate_id=cid,
                        model=model,
                        pools=(
                            PoolSpec(
                                role="combined",
                                engines=comb_workers,
                                gpus_per_engine=comb_tp,
                                tensor_parallel=comb_tp,
                                pipeline_parallel=1,
                                expert_parallel=1,
                                data_parallel=1,
                                device=cfg.device,
                            ),
                        ),
                        fabric=fabric,
                        workload=workload,
                        sla=sla,
                        budget=budget,
                    )
                    emitted.append((cand, batch))

    return tuple(emitted)


def _fraction_json(value: Fraction) -> dict[str, int | float]:
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "decimal": float(value),
    }


def _comparison_point_xy(point: Mapping[str, Any]) -> tuple[Fraction, Fraction]:
    x = point["x_tokens_per_second_per_user"]
    y = point["y_tokens_per_second_per_gpu"]
    return (
        Fraction(x["numerator"], x["denominator"]),
        Fraction(y["numerator"], y["denominator"]),
    )


def _comparison_pareto_points(
    points: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_coordinate: dict[tuple[Fraction, Fraction], dict[str, Any]] = {}
    for point in points:
        coord = _comparison_point_xy(point)
        prior = by_coordinate.get(coord)
        if prior is None or point["candidate_key"] < prior["candidate_key"]:
            by_coordinate[coord] = point
    unique = list(by_coordinate.values())
    frontier: list[dict[str, Any]] = []
    for point in unique:
        x, y = _comparison_point_xy(point)
        dominated = any(
            ox >= x and oy >= y and (ox > x or oy > y)
            for other in unique
            if other is not point
            for ox, oy in (_comparison_point_xy(other),)
        )
        if not dominated:
            frontier.append(point)
    return sorted(
        frontier,
        key=lambda point: (*_comparison_point_xy(point), point["candidate_key"]),
    )


def price_generalized_comparison(
    candidate_batches: Sequence[tuple[DeploymentCandidate, int]],
    *,
    work_lookup: WorkLookup,
    envelope: EnvelopeSpec,
    config: GeneralizedEnumerationConfig | None = None,
    collective_profile_config: CollectiveProfilePricingConfig | None = None,
    handoff_ps: int = 0,
    handoff_source: str = (
        "DECLARED device-roofline comparison excludes a packetized "
        "prefill-to-decode handoff; X4 carries the regime scope"
    ),
) -> dict[str, Any]:
    """Price enumerated candidates and extract the coordinate-deduplicated frontier."""

    cfg = GeneralizedEnumerationConfig() if config is None else config
    merged_partitions: dict[int, DeclaredBytePartition] = {}
    for fam in (cfg.prefill_widths, cfg.decode_widths, cfg.combined_widths):
        if fam is not None and fam.byte_partitions is not None:
            merged_partitions.update(fam.byte_partitions)
    declared_map = merged_partitions if (cfg.enabled and merged_partitions) else None

    points: list[dict[str, Any]] = []
    for cand, decode_batch in candidate_batches:
        prefill_pool = _service_pool(cand, "prefill")
        decode_pool = _service_pool(cand, "decode")
        prefill_work = _resolve_phase_work(
            work_lookup, "prefill", prefill_pool.tensor_parallel
        )
        decode_work = _resolve_phase_work(
            work_lookup, "decode", decode_pool.tensor_parallel
        )

        prefill_helper_cand = DeploymentCandidate(
            candidate_id=f"prefill-pricing-tp{prefill_pool.tensor_parallel}",
            model=cand.model,
            pools=(
                PoolSpec(
                    role="combined",
                    engines=1,
                    gpus_per_engine=prefill_pool.tensor_parallel,
                    tensor_parallel=prefill_pool.tensor_parallel,
                    pipeline_parallel=1,
                    expert_parallel=1,
                    data_parallel=1,
                    device=prefill_pool.device,
                ),
            ),
            fabric=cand.fabric,
            workload=WorkloadPoint(
                None,
                cand.workload.prompt_tokens,
                cand.workload.output_tokens,
                0,
            ),
            sla=cand.sla,
            budget=cand.budget,
        )
        prefill_floor = estimate_decode_step_with_collective_profile(
            prefill_helper_cand,
            1,
            EstimatorInputs(
                model_work=prefill_work,
                envelopes={prefill_pool.device: envelope},
            ),
            None,
            declared_byte_partitions=declared_map,
        ).kernel_floor
        prefill = estimate_prefill_request(
            cand,
            EstimatorInputs(
                model_work=prefill_work,
                envelopes={prefill_pool.device: envelope},
                prefill_service=prefill_floor,
                handoff_ps=handoff_ps,
                handoff_source=handoff_source,
            ),
        )
        decode = estimate_decode_step_with_collective_profile(
            cand,
            decode_batch,
            EstimatorInputs(
                model_work=decode_work,
                envelopes={decode_pool.device: envelope},
            ),
            collective_profile_config,
            declared_byte_partitions=declared_map,
        )

        used_gpus = sum(p.engines * p.gpus_per_engine for p in cand.pools)
        out_tokens = cand.workload.output_tokens
        if prefill_pool is decode_pool:
            req_time_num = (
                Fraction(prefill.request_ps, 1)
                + Fraction(out_tokens * decode.step_ps, decode_batch)
            )
            request_capacity = (
                Fraction(prefill_pool.engines * PICOSECONDS_PER_SECOND, 1)
                / req_time_num
            )
        else:
            prefill_capacity = Fraction(
                prefill_pool.engines * PICOSECONDS_PER_SECOND,
                prefill.request_ps,
            )
            decode_capacity = Fraction(
                decode_pool.engines * decode_batch * PICOSECONDS_PER_SECOND,
                out_tokens * decode.step_ps,
            )
            request_capacity = min(prefill_capacity, decode_capacity)

        x = Fraction(PICOSECONDS_PER_SECOND, decode.step_ps)
        y = request_capacity * out_tokens / used_gpus
        tpot_ok = (
            cand.sla.tpot_target_ps is None
            or decode.step_ps <= cand.sla.tpot_target_ps
        )
        ttft_ok = (
            cand.sla.ttft_target_ps is None
            or prefill.request_ps <= cand.sla.ttft_target_ps
        )
        sla_pass = tpot_ok and ttft_ok

        points.append(
            {
                "candidate_key": candidate_key(cand),
                "candidate_id": cand.candidate_id,
                "configuration": {
                    "prefill_tp": prefill_pool.tensor_parallel,
                    "prefill_workers": prefill_pool.engines,
                    "decode_tp": decode_pool.tensor_parallel,
                    "decode_workers": decode_pool.engines,
                    "decode_batch": decode_batch,
                    "used_gpus": used_gpus,
                },
                "efficiency": float(envelope.efficiency),
                "point_class": "ESTIMATE",
                "decode_step_ps": decode.step_ps,
                "prefill_request_ps": prefill.request_ps,
                "x_tokens_per_second_per_user": _fraction_json(x),
                "y_tokens_per_second_per_gpu": _fraction_json(y),
                "request_capacity_per_second": _fraction_json(request_capacity),
                "sla_pass": sla_pass,
                "decode_stamp": estimate_stamp_to_json(decode.stamp),
                "prefill_stamp": estimate_stamp_to_json(prefill.stamp),
            }
        )

    eligible = [point for point in points if point["sla_pass"]]
    frontier = _comparison_pareto_points(eligible)
    return {
        "point_class": "ESTIMATE",
        "candidate_count": len(points),
        "service_feasible_count": len(eligible),
        "frontier_count": len(frontier),
        "frontier": frontier,
        "points": points,
    }


# ============================================================================
# DEPLOY-10: Display-only external planner & serving comparison adapters
# ============================================================================


@dataclass(frozen=True, slots=True)
class ExternalComparisonSourcePin:
    """Strict provenance pin required by every DEPLOY-10 display-only adapter."""

    adapter_kind: str
    tool: str
    tool_version: str
    database: str
    workload_id: str
    prompt_tokens: int
    output_tokens: int
    expected_source_sha256: str

    def __post_init__(self) -> None:
        kind = _require_nonblank_str(self.adapter_kind, "pin.adapter_kind")
        if kind not in EXTERNAL_COMPARISON_ADAPTER_KINDS:
            raise ValueError(
                f"pin.adapter_kind: unsupported adapter {kind!r}; "
                f"expected one of {sorted(EXTERNAL_COMPARISON_ADAPTER_KINDS)}"
            )
        _require_nonblank_str(self.tool, "pin.tool")
        _require_nonblank_str(self.tool_version, "pin.tool_version")
        _require_nonblank_str(self.database, "pin.database")
        _require_nonblank_str(self.workload_id, "pin.workload_id")
        _require_positive_int(self.prompt_tokens, "pin.prompt_tokens")
        _require_positive_int(self.output_tokens, "pin.output_tokens")
        _require_sha256(self.expected_source_sha256, "pin.expected_source_sha256")


@dataclass(frozen=True, slots=True)
class ExternalComparisonRow:
    """One display-only MEASURED-EXTERNAL row emitted by a comparison adapter."""

    row_index: int
    anchor_id: str
    label: str
    tool: str
    tool_version: str
    database: str
    workload_id: str
    source_sha256: str
    y_tokens_per_second_per_gpu: Fraction
    x_tokens_per_second_per_user: Fraction | None = None
    ttft_ms: str | None = None
    tpot_ms: str | None = None
    concurrency: int | None = None
    used_gpus: int | None = None
    evidence_class: str = EvidenceClass.MEASURED_EXTERNAL.value

    def __post_init__(self) -> None:
        _require_positive_int(self.row_index, "external_row.row_index")
        _require_nonblank_str(self.anchor_id, "external_row.anchor_id")
        _require_nonblank_str(self.label, "external_row.label")
        _require_nonblank_str(self.tool, "external_row.tool")
        _require_nonblank_str(self.tool_version, "external_row.tool_version")
        _require_nonblank_str(self.database, "external_row.database")
        _require_nonblank_str(self.workload_id, "external_row.workload_id")
        _require_sha256(self.source_sha256, "external_row.source_sha256")
        if (
            not isinstance(self.y_tokens_per_second_per_gpu, Fraction)
            or self.y_tokens_per_second_per_gpu <= 0
        ):
            raise ValueError(
                "external_row.y_tokens_per_second_per_gpu: expected a positive Fraction"
            )
        if self.x_tokens_per_second_per_user is not None and (
            not isinstance(self.x_tokens_per_second_per_user, Fraction)
            or self.x_tokens_per_second_per_user <= 0
        ):
            raise ValueError(
                "external_row.x_tokens_per_second_per_user: expected None or positive Fraction"
            )
        if self.evidence_class != EvidenceClass.MEASURED_EXTERNAL.value:
            raise ValueError(
                "external_row.evidence_class: must be 'MEASURED-EXTERNAL'"
            )

    def to_external_anchor(self) -> ExternalAnchor:
        return ExternalAnchor(
            anchor_id=self.anchor_id,
            label=self.label,
            y_tokens_per_second_per_gpu=self.y_tokens_per_second_per_gpu,
            x_tokens_per_second_per_request=self.x_tokens_per_second_per_user,
            point_class=PointClass.MEASURED,
        )


@dataclass(frozen=True, slots=True)
class ExternalComparisonBundle:
    """Verified external display bundle holding pinned provenance and rows."""

    pin: ExternalComparisonSourcePin
    observed_source_sha256: str
    rows: tuple[ExternalComparisonRow, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.pin, ExternalComparisonSourcePin):
            raise TypeError("bundle.pin: expected ExternalComparisonSourcePin")
        self.pin.__post_init__()
        sha = _require_sha256(
            self.observed_source_sha256, "bundle.observed_source_sha256"
        )
        if sha != self.pin.expected_source_sha256:
            raise ValueError(
                "bundle.observed_source_sha256: disagrees with pin.expected_source_sha256"
            )
        rows = _require_tuple(self.rows, "bundle.rows")
        if not rows:
            raise ValueError("bundle.rows: must contain at least one external row")
        for idx, row in enumerate(rows):
            if not isinstance(row, ExternalComparisonRow):
                raise TypeError(
                    f"bundle.rows[{idx}]: expected ExternalComparisonRow"
                )
            row.__post_init__()

    def to_external_anchors(self) -> tuple[ExternalAnchor, ...]:
        return tuple(row.to_external_anchor() for row in self.rows)


def _parse_positive_fraction(raw: object, path: str) -> Fraction:
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"{path}: expected a positive number")
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{path}: expected a nonblank numeric value")
    val = Fraction(Decimal(text))
    if val <= 0:
        raise ValueError(f"{path}: expected a positive value, got {val}")
    return val


def _parse_optional_positive_fraction(raw: object, path: str) -> Fraction | None:
    if raw is None:
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    return _parse_positive_fraction(raw, path)


def load_external_comparison_bundle(
    pin: ExternalComparisonSourcePin,
    source_bytes: bytes,
) -> ExternalComparisonBundle:
    """Verify source_bytes SHA-256 and parse display-only MEASURED-EXTERNAL rows."""

    if not isinstance(pin, ExternalComparisonSourcePin):
        raise TypeError("pin: expected ExternalComparisonSourcePin")
    pin.__post_init__()
    if not isinstance(source_bytes, (bytes, bytearray)):
        raise TypeError("source_bytes: expected raw bytes")
    raw_bytes = bytes(source_bytes)
    observed_sha = hashlib.sha256(raw_bytes).hexdigest()
    if observed_sha != pin.expected_source_sha256:
        raise ValueError(
            f"external source SHA-256 mismatch: observed {observed_sha}, "
            f"expected {pin.expected_source_sha256}"
        )

    text = raw_bytes.decode("utf-8")
    rows: list[ExternalComparisonRow] = []

    if pin.adapter_kind == "aiconfigurator-csv-v1":
        reader = csv.DictReader(io.StringIO(text))
        for idx, rec in enumerate(reader, start=1):
            x_val = _parse_optional_positive_fraction(
                rec.get("tokens/s/user"), f"row[{idx}].tokens/s/user"
            )
            y_val = _parse_positive_fraction(
                rec.get("tokens/s/gpu"), f"row[{idx}].tokens/s/gpu"
            )
            rows.append(
                ExternalComparisonRow(
                    row_index=idx,
                    anchor_id=f"{pin.tool}-{pin.tool_version}-r{idx}",
                    label=f"{pin.tool} {pin.tool_version} ({pin.database}) row {idx}",
                    tool=pin.tool,
                    tool_version=pin.tool_version,
                    database=pin.database,
                    workload_id=pin.workload_id,
                    source_sha256=observed_sha,
                    x_tokens_per_second_per_user=x_val,
                    y_tokens_per_second_per_gpu=y_val,
                    ttft_ms=rec.get("ttft"),
                    tpot_ms=rec.get("tpot"),
                    concurrency=(
                        int(rec["concurrency"]) if rec.get("concurrency") else None
                    ),
                    used_gpus=(
                        int(rec["num_total_gpus"])
                        if rec.get("num_total_gpus")
                        else None
                    ),
                )
            )
    elif pin.adapter_kind == "external-planner-csv-v1":
        reader = csv.DictReader(io.StringIO(text))
        for idx, rec in enumerate(reader, start=1):
            x_val = _parse_optional_positive_fraction(
                rec.get("tokens_per_second_per_user"),
                f"row[{idx}].tokens_per_second_per_user",
            )
            y_val = _parse_positive_fraction(
                rec.get("tokens_per_second_per_gpu"),
                f"row[{idx}].tokens_per_second_per_gpu",
            )
            rows.append(
                ExternalComparisonRow(
                    row_index=idx,
                    anchor_id=f"{pin.tool}-{pin.tool_version}-r{idx}",
                    label=f"{pin.tool} {pin.tool_version} ({pin.database}) row {idx}",
                    tool=pin.tool,
                    tool_version=pin.tool_version,
                    database=pin.database,
                    workload_id=pin.workload_id,
                    source_sha256=observed_sha,
                    x_tokens_per_second_per_user=x_val,
                    y_tokens_per_second_per_gpu=y_val,
                    ttft_ms=rec.get("ttft_ms") or None,
                    tpot_ms=rec.get("tpot_ms") or None,
                    concurrency=(
                        int(rec["concurrency"]) if rec.get("concurrency") else None
                    ),
                    used_gpus=(
                        int(rec["num_gpus"]) if rec.get("num_gpus") else None
                    ),
                )
            )
    elif pin.adapter_kind == "vllm-benchmark-serving-json-v1":
        parsed = json.loads(text)
        records = parsed["runs"] if isinstance(parsed, Mapping) and "runs" in parsed else parsed
        if not isinstance(records, list) or not records:
            raise ValueError(
                "vllm-benchmark-serving-json-v1: expected non-empty JSON list or {'runs': [...]}"
            )
        for idx, rec in enumerate(records, start=1):
            if not isinstance(rec, Mapping):
                raise TypeError(f"runs[{idx}]: expected object")
            num_gpus = _require_positive_int(
                rec.get("num_gpus"), f"runs[{idx}].num_gpus"
            )
            out_tput = _parse_positive_fraction(
                rec.get("output_throughput"), f"runs[{idx}].output_throughput"
            )
            y_val = out_tput / num_gpus
            tpot_raw = rec.get("mean_tpot_ms")
            x_val = (
                None
                if tpot_raw is None
                else Fraction(1000, 1)
                / _parse_positive_fraction(tpot_raw, f"runs[{idx}].mean_tpot_ms")
            )
            rows.append(
                ExternalComparisonRow(
                    row_index=idx,
                    anchor_id=f"{pin.tool}-{pin.tool_version}-r{idx}",
                    label=f"{pin.tool} {pin.tool_version} ({pin.database}) row {idx}",
                    tool=pin.tool,
                    tool_version=pin.tool_version,
                    database=pin.database,
                    workload_id=pin.workload_id,
                    source_sha256=observed_sha,
                    x_tokens_per_second_per_user=x_val,
                    y_tokens_per_second_per_gpu=y_val,
                    ttft_ms=(
                        None
                        if rec.get("mean_ttft_ms") is None
                        else str(rec["mean_ttft_ms"])
                    ),
                    tpot_ms=None if tpot_raw is None else str(tpot_raw),
                    concurrency=rec.get("max_concurrency"),
                    used_gpus=num_gpus,
                )
            )
    elif pin.adapter_kind == "sglang-bench-serving-jsonl-v1":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            raise ValueError(
                "sglang-bench-serving-jsonl-v1: expected at least one JSONL record"
            )
        for idx, ln in enumerate(lines, start=1):
            rec = json.loads(ln)
            if not isinstance(rec, Mapping):
                raise TypeError(f"jsonl[{idx}]: expected object")
            num_gpus = _require_positive_int(
                rec.get("num_gpus"), f"jsonl[{idx}].num_gpus"
            )
            out_tput = _parse_positive_fraction(
                rec.get("output_throughput"), f"jsonl[{idx}].output_throughput"
            )
            y_val = out_tput / num_gpus
            tpot_raw = rec.get("mean_tpot_ms")
            x_val = (
                None
                if tpot_raw is None
                else Fraction(1000, 1)
                / _parse_positive_fraction(tpot_raw, f"jsonl[{idx}].mean_tpot_ms")
            )
            rows.append(
                ExternalComparisonRow(
                    row_index=idx,
                    anchor_id=f"{pin.tool}-{pin.tool_version}-r{idx}",
                    label=f"{pin.tool} {pin.tool_version} ({pin.database}) row {idx}",
                    tool=pin.tool,
                    tool_version=pin.tool_version,
                    database=pin.database,
                    workload_id=pin.workload_id,
                    source_sha256=observed_sha,
                    x_tokens_per_second_per_user=x_val,
                    y_tokens_per_second_per_gpu=y_val,
                    ttft_ms=(
                        None
                        if rec.get("mean_ttft_ms") is None
                        else str(rec["mean_ttft_ms"])
                    ),
                    tpot_ms=None if tpot_raw is None else str(tpot_raw),
                    concurrency=rec.get("max_concurrency"),
                    used_gpus=num_gpus,
                )
            )

    return ExternalComparisonBundle(
        pin=pin,
        observed_source_sha256=observed_sha,
        rows=tuple(rows),
    )


def attach_display_only_comparisons(
    record: FrontierRecord,
    bundles: Sequence[ExternalComparisonBundle] = (),
) -> FrontierRecord:
    """Attach display-only external anchors; return record untouched when bundles is empty."""

    if not isinstance(record, FrontierRecord):
        raise TypeError("record: expected FrontierRecord")
    record.__post_init__()
    bundle_tuple = tuple(bundles)
    if not bundle_tuple:
        return record
    extra_anchors: list[ExternalAnchor] = list(record.anchors)
    for idx, bundle in enumerate(bundle_tuple):
        if not isinstance(bundle, ExternalComparisonBundle):
            raise TypeError(
                f"bundles[{idx}]: expected ExternalComparisonBundle"
            )
        bundle.__post_init__()
        extra_anchors.extend(bundle.to_external_anchors())
    return FrontierRecord(
        candidates=record.candidates,
        anchors=tuple(extra_anchors),
    )


def prepare_comparison_plot_data(
    result: Mapping[str, Any],
    bundles: Sequence[ExternalComparisonBundle] = (),
) -> dict[str, Any]:
    """Build frontier_comparison_v1 plot data; byte-exact identity when bundles is empty."""

    if result.get("schema") != "simllm-frontier-comparison-study-v1":
        raise ValueError(f"unexpected result schema {result.get('schema')!r}")
    families = result["families"]
    arms = []
    for arm in ("0.6", "0.8", "1.0"):
        frontier = families["X3"]["arms"][arm]["frontier"]
        arms.append(
            {
                "efficiency": arm,
                "point_class": "ESTIMATE",
                **_COMPARISON_ARM_STYLES[arm],
                "points": [
                    {
                        "x": float(point["x_tokens_per_second_per_user"]["decimal"]),
                        "y": float(point["y_tokens_per_second_per_gpu"]["decimal"]),
                        "candidate_id": point["candidate_id"],
                    }
                    for point in frontier
                ],
            }
        )
    external = [
        {
            "row": row["row"],
            "x": float(row["x_tokens_per_second_per_user"]),
            "y": float(row["y_tokens_per_second_per_gpu"]),
            "point_class": row["evidence_class"],
            "x3c_pass": row["x3c"]["passed"],
        }
        for row in families["X3"]["external_rows"]
    ]
    all_x = [point["x"] for arm in arms for point in arm["points"]] + [
        point["x"] for point in external
    ]
    all_y = [point["y"] for arm in arms for point in arm["points"]] + [
        point["y"] for point in external
    ]

    bundle_tuple = tuple(bundles)
    extra_series: list[dict[str, Any]] = []
    for idx, bundle in enumerate(bundle_tuple):
        if not isinstance(bundle, ExternalComparisonBundle):
            raise TypeError(f"bundles[{idx}]: expected ExternalComparisonBundle")
        bundle.__post_init__()
        pts = []
        for row in bundle.rows:
            x_float = (
                None
                if row.x_tokens_per_second_per_user is None
                else float(row.x_tokens_per_second_per_user)
            )
            y_float = float(row.y_tokens_per_second_per_gpu)
            if x_float is not None:
                all_x.append(x_float)
            all_y.append(y_float)
            pts.append(
                {
                    "row": row.row_index,
                    "anchor_id": row.anchor_id,
                    "x": x_float,
                    "y": y_float,
                    "y_only": x_float is None,
                    "point_class": row.evidence_class,
                }
            )
        extra_series.append(
            {
                "adapter_kind": bundle.pin.adapter_kind,
                "tool": bundle.pin.tool,
                "tool_version": bundle.pin.tool_version,
                "database": bundle.pin.database,
                "workload_id": bundle.pin.workload_id,
                "source_sha256": bundle.observed_source_sha256,
                "evidence_class": EvidenceClass.MEASURED_EXTERNAL.value,
                "points": pts,
            }
        )

    base = {
        "axes": {
            "x": {
                "label": "Per-user output speed (tokens/s/user)",
                "scale": "log",
                "limits": [min(all_x) * 0.8, max(all_x) * 1.15],
            },
            "y": {
                "label": "Output throughput (tokens/s/GPU)",
                "scale": "log",
                "limits": [min(all_y) * 0.7, max(all_y) * 1.2],
            },
            "optimal_corner": "upper-right",
        },
        "arms": arms,
        "external": external,
        "x3c": {
            "passed": families["X3"]["X3c"]["passed"],
            "denominator": families["X3"]["X3c"]["denominator"],
            "acceptance_minimum": families["X3"]["X3c"]["acceptance_minimum"],
        },
        "caption": (
            "All SimLLM curves are ESTIMATE classes. External diamonds are "
            "MEASURED-EXTERNAL display points from aiconfigurator 0.11.0 and "
            "its h200_sxm TensorRT-LLM 1.3.0rc10 database. The X4 ladder "
            "regime applies here: contention-free point-to-point legs differ "
            "by about 1.6 percent between ideal and packet rungs, while the "
            "frozen eight-into-one fan-in cell is about 8x and is not claimed "
            "for this workload. Source: frontier_ladder_v1."
        ),
    }
    if extra_series:
        base["external_bundles"] = extra_series
    return base


@dataclass(frozen=True, slots=True)
class ExternalComparisonIsolationReport:
    """DEPLOY-10 proof record from process interception and estimator-input inspection."""

    intercepted_process_attempts: int
    inspected_estimator_calls: int
    external_terms_in_estimator_inputs: int
    external_terms_in_priced_stamps: int
    attached_external_rows: int
    priced_candidates_sha256: str


@contextlib.contextmanager
def _intercept_all_process_creation(attempts: list[str]):
    orig_popen = subprocess.Popen
    orig_spawn = getattr(os, "posix_spawn", None)
    orig_mp_start = multiprocessing.Process.start

    def _blocked(*args: object, **kwargs: object) -> Any:
        detail = f"args={args!r}, kwargs={kwargs!r}"
        attempts.append(detail)
        raise RuntimeError(f"process creation forbidden during isolated pricing: {detail}")

    subprocess.Popen = _blocked  # type: ignore[assignment]
    if orig_spawn is not None:
        os.posix_spawn = _blocked  # type: ignore[assignment]
    multiprocessing.Process.start = _blocked  # type: ignore[assignment]
    try:
        yield
    finally:
        subprocess.Popen = orig_popen  # type: ignore[assignment]
        if orig_spawn is not None:
            os.posix_spawn = orig_spawn  # type: ignore[assignment]
        multiprocessing.Process.start = orig_mp_start  # type: ignore[assignment]


def run_isolated_comparison_pricing(
    candidates: Iterable[DeploymentCandidate],
    batches: Iterable[int],
    inputs: ScanInputs,
    *,
    bundles: Sequence[ExternalComparisonBundle] = (),
    collective_profile_config: CollectiveProfilePricingConfig | None = None,
    declared_byte_partitions: Mapping[int, DeclaredBytePartition] | None = None,
) -> tuple[FrontierRecord, ExternalComparisonIsolationReport]:
    """Run pricing under process interception + estimator-input inspection, then attach display rows."""

    if not isinstance(inputs, ScanInputs):
        raise TypeError("inputs: expected ScanInputs")
    inputs.__post_init__()
    bundle_tuple = tuple(bundles)
    forbidden_tokens: set[str] = set()
    for idx, bundle in enumerate(bundle_tuple):
        if not isinstance(bundle, ExternalComparisonBundle):
            raise TypeError(f"bundles[{idx}]: expected ExternalComparisonBundle")
        bundle.__post_init__()
        forbidden_tokens.add(bundle.observed_source_sha256)
        for row in bundle.rows:
            forbidden_tokens.add(row.anchor_id)

    inspected_calls = 0
    external_input_terms = 0

    def _inspecting_resolver(
        cand: DeploymentCandidate, batch: int
    ) -> EstimatorInputs:
        nonlocal inspected_calls, external_input_terms
        inspected_calls += 1
        resolved = inputs.resolve_estimator(cand, batch)
        if resolved.surface_evidence is EvidenceClass.MEASURED_EXTERNAL:
            external_input_terms += 1
            raise ValueError(
                "isolated comparison pricing forbids MEASURED-EXTERNAL batch surfaces"
            )
        if (
            resolved.prefill_service is not None
            and resolved.prefill_service.evidence is EvidenceClass.MEASURED_EXTERNAL
        ):
            external_input_terms += 1
            raise ValueError(
                "isolated comparison pricing forbids MEASURED-EXTERNAL prefill_service"
            )
        sources_to_check = [resolved.model_work.source]
        if resolved.surface_source is not None:
            sources_to_check.append(resolved.surface_source)
        if resolved.handoff_source is not None:
            sources_to_check.append(resolved.handoff_source)
        if resolved.prefill_service is not None:
            sources_to_check.append(resolved.prefill_service.source)
        for src in sources_to_check:
            for tok in forbidden_tokens:
                if tok and tok in src:
                    external_input_terms += 1
                    raise ValueError(
                        f"isolated comparison pricing detected external adapter marker {tok!r} in EstimatorInputs"
                    )
        return resolved

    wrapped_inputs = ScanInputs(
        estimator_inputs=_inspecting_resolver,
        static_rank_bytes_per_pool=inputs.static_rank_bytes_per_pool,
        device_hbm_capacity_bytes=inputs.device_hbm_capacity_bytes,
        anchors=inputs.anchors,
        configuration_labels=inputs.configuration_labels,
    )

    attempts: list[str] = []
    with _intercept_all_process_creation(attempts):
        priced_only = scan_with_collective_profile(
            candidates,
            batches,
            wrapped_inputs,
            collective_profile_config,
            declared_byte_partitions=declared_byte_partitions,
        )

    external_stamp_terms = sum(
        1
        for point in priced_only.points
        for term in point.stamp.terms
        if term.estimate.evidence is EvidenceClass.MEASURED_EXTERNAL
    )
    if external_stamp_terms != 0:
        raise ValueError(
            "isolated comparison pricing emitted MEASURED-EXTERNAL terms in priced stamps"
        )

    priced_wire = frontier_record_to_json(priced_only)
    priced_candidates_sha = _canonical_json_sha256(priced_wire["candidates"])
    with_overlays = attach_display_only_comparisons(priced_only, bundle_tuple)
    attached_rows = sum(len(b.rows) for b in bundle_tuple)

    report = ExternalComparisonIsolationReport(
        intercepted_process_attempts=len(attempts),
        inspected_estimator_calls=inspected_calls,
        external_terms_in_estimator_inputs=external_input_terms,
        external_terms_in_priced_stamps=external_stamp_terms,
        attached_external_rows=attached_rows,
        priced_candidates_sha256=priced_candidates_sha,
    )
    return with_overlays, report


__all__ = [
    "EXTERNAL_COMPARISON_ADAPTER_KINDS",
    "FORBIDDEN_SGLANG_SCHEDULER_FIELDS",
    "FROZEN_COMPARISON_BATCH_LADDER",
    "FROZEN_COMPARISON_DECODE_CONTEXT_TOKENS",
    "FROZEN_COMPARISON_GPU_BUDGET",
    "FROZEN_COMPARISON_INVENTORY_SHA256",
    "FROZEN_COMPARISON_OUTPUT_TOKENS",
    "FROZEN_COMPARISON_PROMPT_TOKENS",
    "FROZEN_COMPARISON_TPOT_TARGET_PS",
    "FROZEN_COMPARISON_TP_WIDTHS",
    "FROZEN_COMPARISON_TTFT_TARGET_PS",
    "CollectiveProfilePricingConfig",
    "DeclaredBatchFamily",
    "DeclaredBytePartition",
    "DeclaredWidthFamily",
    "ExternalComparisonBundle",
    "ExternalComparisonIsolationReport",
    "ExternalComparisonRow",
    "ExternalComparisonSourcePin",
    "GeneralizedEnumerationConfig",
    "MultiprocessScanConfig",
    "SglangCandidateBuildConfig",
    "SglangRoleServerConfig",
    "attach_display_only_comparisons",
    "candidate_from_sglang_inventory",
    "enumerate_deployment_candidates",
    "estimate_decode_step_with_collective_profile",
    "load_external_comparison_bundle",
    "prepare_comparison_plot_data",
    "price_generalized_comparison",
    "run_isolated_comparison_pricing",
    "scan_parallel",
    "scan_with_collective_profile",
]
