"""Strict readers and bypass checks for native RNIC session records."""

from __future__ import annotations

import csv
import enum
import hashlib
import io
import itertools
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from simllm.core._wire import (
    _array,
    _boolean,
    _fields,
    _integer,
    _object,
    _optional_integer,
    _optional_string,
    _string,
)

RNIC_EFFECTIVE_HARDWARE_SCHEMA = "simllm-rnic-effective-hardware-v1"
RNIC_EFFECTIVE_HARDWARE_HOST_MEMORY_SCHEMA = "simllm-rnic-effective-hardware-v2"
RNIC_EFFECTIVE_HARDWARE_SUBMISSION_SCHEMA = "simllm-rnic-effective-hardware-v3"
RNIC_SESSION_CONFIG_SCHEMA = "simllm-rnic-session-config-v1"
RNIC_SESSION_RESULT_SCHEMA = "simllm-rnic-session-result-v1"
RNIC_BOOKKEEPING_SCHEMA = "simllm-rnic-bookkeeping-v1"
RNIC_BOOKKEEPING_V2_SCHEMA = "simllm-rnic-bookkeeping-v2"

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_INT64_MAX = (1 << 63) - 1
_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1
_BYPASS_PARAMETER_RE = re.compile(r"[a-z][a-z0-9_]*\Z")
_BYPASS_PARAMETER_EXCLUSIONS = frozenset(
    {
        "argv",
        "binary",
        "command",
        "command_line",
        "completion_csv",
        "completion_output",
        "executable",
        "goal",
        "goal_bin",
        "goal_binary",
        "output",
        "profile",
        "random_seed",
        "rnic_profile",
        "seed",
        "topo",
        "topology",
    }
)
_WQE_TIMELINE_FIELDS = {
    "admitted_at_ps",
    "cqe_visible_at_ps",
    "doorbell_seen_at_ps",
    "doorbelled_at_ps",
    "first_packet_at_ps",
    "last_packet_at_ps",
    "network_accepted_at_ps",
    "network_outcome_at_ps",
    "polled_at_ps",
    "posted_at_ps",
    "qpc_ready_at_ps",
    "sq_reclaimed_at_ps",
    "transport_retired_at_ps",
    "wqe_fetch_begin_at_ps",
    "wqe_fetch_end_at_ps",
}
_WQE_TIMELINE_V2_FIELDS = _WQE_TIMELINE_FIELDS | {
    "derived_start_latency_ps",
    "ibverbs_entry_at_ps",
    "matched_at_ps",
    "reclaimed_at_ps",
}
_WQE_V2_OPCODES = {
    "atomic_cmp_and_swp",
    "atomic_fetch_and_add",
    "rdma_read",
    "rdma_write",
    "recv",
    "send",
    "send_with_imm",
}
_WQE_V2_ONE_SIDED_OPCODES = {
    "atomic_cmp_and_swp",
    "atomic_fetch_and_add",
    "rdma_read",
    "rdma_write",
}
_WQE_V2_STATUSES = {
    "flush_error",
    "network_rejected",
    "rnr_retry_exceeded",
    "success",
    "transport_error",
}
_WQE_V2_RECLAIM_REASONS = {
    "later_signaled_cq_poll",
    "modeled_drain",
    "qp_teardown",
    "signaled_cq_poll",
}
_COMPLETION_CSV_HEADER = (
    "profile",
    "flow_id",
    "source",
    "destination",
    "tag",
    "payload_bytes",
    "start_time_ps",
    "completion_time_ps",
    "fct_ps",
    "wqe_id",
    "sq_id",
    "rq_id",
    "cq_id",
    "sq_post_sequence",
    "sq_dispatch_sequence",
    "cq_post_sequence",
    "cq_consume_sequence",
    "transport_kind",
    "transport_object_id",
)
_EXPECTED_INACTIVE_HASH_GUARDS = frozenset(
    {
        "correlation_identity",
        "disabled_dma_payload",
        "disabled_path_payload",
        "path_declaration_order",
        "policy_permutation",
        "session_id",
        "unused_nonposted_data_credits",
    }
)
_EXPECTED_PROJECTION_CHECKS = frozenset(
    {"native_timestamps", "no_structural_rq", "one_to_one", "stable_keys"}
)
_EXPECTED_AUTHORITY_NEGATIVE_CONTROLS = frozenset(
    {
        "both_rejected",
        "failed_counters_unchanged",
        "neither_rejected",
        "wrong_legacy_rejected",
        "wrong_native_rejected",
    }
)
_EXPECTED_SENSITIVITY_BY_GROUP = {
    "scalar": frozenset(
        {
            "dma.enabled.activation",
            "network.enabled",
            "qpc.enabled",
            "work_queue.cq_depth",
            "work_queue.cqe_write_service_ps",
            "work_queue.doorbell_service_ps",
            "work_queue.qpc_lookup_service_ps",
            "work_queue.scheduler_service_ps",
            "work_queue.sq_depth",
            "work_queue.wqe_fetch_service_ps",
        }
    ),
    "dma_binding": frozenset(
        {
            "fabric_scope",
            "pcie_completion_ordering_domain",
            "pcie_cq_first_byte_offset",
            "pcie_cq_memory_path_id",
            "pcie_cqe_bytes",
            "pcie_doorbell_record_bytes",
            "pcie_doorbell_record_first_byte_offset",
            "pcie_doorbell_record_path_id",
            "pcie_sq_first_byte_offset",
            "pcie_sq_memory_path_id",
            "pcie_submission_ordering_domain",
            "pcie_uar_doorbell_bytes",
            "pcie_uar_first_byte_offset",
            "pcie_uar_path_id",
            "pcie_wqe_bytes",
            "shared_ordering_domain_namespace",
        }
    ),
    "pcie_fabric": frozenset(
        {
            "analytical_seed",
            "completion_buffer_bytes",
            "completion_buffer_release_latency_ps",
            "completion_overhead_bytes",
            "credit_return_latency_ps",
            "data_credit_unit_bytes",
            "device_to_host_credits.completion_data_credits",
            "device_to_host_credits.completion_header_credits",
            "device_to_host_credits.nonposted_header_credits",
            "device_to_host_credits.posted_data_credits",
            "device_to_host_credits.posted_header_credits",
            "generation",
            "host_store_latency_ps",
            "host_to_device_credits.completion_data_credits",
            "host_to_device_credits.completion_header_credits",
            "host_to_device_credits.nonposted_header_credits",
            "host_to_device_credits.posted_data_credits",
            "host_to_device_credits.posted_header_credits",
            "lane_count",
            "max_outstanding_read_requests",
            "max_payload_size_bytes",
            "max_read_request_size_bytes",
            "max_tlps_per_transaction",
            "posted_write_overhead_bytes",
            "posted_write_visibility_latency_ps",
            "read_completion_boundary_bytes",
            "read_completion_latency_ps",
            "read_request_overhead_bytes",
        }
    ),
    "pcie_path": frozenset({"base_latency_ps", "enabled", "endpoint", "path_id"}),
    "analytical": frozenset(
        {
            "component.acs.activation",
            "component.ddio_miss.activation",
            "component.gpu_direct.activation",
            "component.iommu.activation",
            "component.numa.activation",
            "component.switch_path.activation",
            "profile.gaussian.activation",
            "profile.gaussian_tail_mixture.activation",
            "profile.incidence_probability_ppm",
            "profile.mean_ps",
            "profile.standard_deviation_ps",
            "profile.tail_mean_ps",
            "profile.tail_probability_ppm",
            "profile.tail_standard_deviation_ps",
        }
    ),
}


class RnicHardwareMode(enum.Enum):
    STRUCTURAL = "structural"
    BYPASS = "bypass"


class RnicWqeAuthority(enum.Enum):
    NATIVE = "SimllmNativeRnicSession"
    ATLAHS_LEDGER = "AtlahsWqeLedger"


@dataclass(frozen=True)
class DeclaredRxServiceConfig:
    """Explicit declared receive-serializer geometry for strict RNIC sessions."""

    beat_bytes: int
    period_ps: int
    phase_ps: int
    token_capacity_bytes: int
    drain_bps: int
    ingress_bytes: int = 0
    ready_semantics: str = "continuously_ready"
    mode: str = "serialized_packet_beats"

    def __post_init__(self) -> None:
        _receive_service_dict(
            {
                "beat_bytes": self.beat_bytes,
                "drain_bps": self.drain_bps,
                "ingress_bytes": self.ingress_bytes,
                "mode": self.mode,
                "period_ps": self.period_ps,
                "phase_ps": self.phase_ps,
                "ready_semantics": self.ready_semantics,
                "token_capacity_bytes": self.token_capacity_bytes,
            },
            "DeclaredRxServiceConfig",
        )

    def to_effective_hardware_dict(self) -> dict[str, Any]:
        return {
            "beat_bytes": self.beat_bytes,
            "drain_bps": self.drain_bps,
            "ingress_bytes": self.ingress_bytes,
            "mode": self.mode,
            "period_ps": self.period_ps,
            "phase_ps": self.phase_ps,
            "ready_semantics": self.ready_semantics,
            "token_capacity_bytes": self.token_capacity_bytes,
        }

    @classmethod
    def from_effective_hardware_dict(
        cls, value: Any, path: str = "network.receive_service"
    ) -> DeclaredRxServiceConfig:
        parsed = _receive_service_dict(value, path)
        return cls(**parsed)


@dataclass(frozen=True)
class RnicSessionConfigRecord:
    session_id: str
    hardware_mode: RnicHardwareMode
    authority: RnicWqeAuthority
    transport_policy: str
    hardware_config_sha256: str | None
    effective_hardware: Mapping[str, Any] | None


@dataclass(frozen=True)
class RnicAuthorityCounters:
    native_session_constructed: int
    legacy_ledger_constructed: int
    native_posts: int
    legacy_mutations: int


@dataclass(frozen=True)
class RnicWqeProjectionKey:
    session_id: str
    endpoint: int
    wq_kind: str
    wq_id: int
    post_sequence: int


@dataclass(frozen=True)
class RnicWqeTimeline:
    posted_at_ps: int
    doorbelled_at_ps: int | None
    doorbell_seen_at_ps: int | None
    wqe_fetch_begin_at_ps: int | None
    wqe_fetch_end_at_ps: int | None
    qpc_ready_at_ps: int | None
    admitted_at_ps: int | None
    network_accepted_at_ps: int | None
    network_outcome_at_ps: int | None
    first_packet_at_ps: int | None
    last_packet_at_ps: int | None
    transport_retired_at_ps: int | None
    cqe_visible_at_ps: int | None
    polled_at_ps: int | None
    sq_reclaimed_at_ps: int | None
    ibverbs_entry_at_ps: int | None = None
    matched_at_ps: int | None = None
    reclaimed_at_ps: int | None = None
    derived_start_latency_ps: int | None = None


@dataclass(frozen=True)
class RnicWqeProjectionRecord:
    key: RnicWqeProjectionKey
    wqe_id: int
    wr_id: int | None
    flow_id: int
    flow_tag: int
    source: int
    destination: int
    payload_bytes: int
    qpn: int | None
    signaled: bool
    opcode: str
    timeline: RnicWqeTimeline
    state: str
    completion_status: str | None
    cq_id: int
    cqe_sequence: int | None
    cq_producer_index: int | None
    cq_consume_sequence: int | None
    transport_kind: str
    transport_object_id: int
    fence: bool = False
    inline_data: bool = False
    wqebb_count: int = 1
    sq_reclaim_reason: str | None = None
    reclaimed_by_post_sequence: int | None = None


@dataclass(frozen=True)
class RnicRxMatchProjection:
    send_key: RnicWqeProjectionKey
    receive_key: RnicWqeProjectionKey
    matched_at_ps: int
    matched_qpn: int
    matched_bytes: int


@dataclass(frozen=True)
class RnicCompletionProjection:
    profile: str
    flow_id: int
    source: int
    destination: int
    tag: int
    payload_bytes: int
    start_time_ps: int
    completion_time_ps: int
    fct_ps: int
    wqe_id: int | None
    sq_id: int | None
    rq_id: int | None
    cq_id: int | None
    sq_post_sequence: int | None
    sq_dispatch_sequence: int | None
    cq_post_sequence: int | None
    cq_consume_sequence: int | None
    transport_kind: str | None
    transport_object_id: int | None


@dataclass(frozen=True)
class RnicSessionResultRecord:
    session_id: str
    hardware_mode: RnicHardwareMode
    authority: RnicWqeAuthority
    transport_policy: str
    hardware_config_sha256: str | None
    authority_counters: RnicAuthorityCounters
    quiescent: bool
    wqes: tuple[RnicWqeProjectionRecord, ...]
    completion_rows: tuple[RnicCompletionProjection, ...]


@dataclass(frozen=True)
class RnicBookkeepingProjection:
    session_id: str
    hardware_mode: RnicHardwareMode
    authority: RnicWqeAuthority
    hardware_config_sha256: str | None
    wqes: tuple[RnicWqeProjectionRecord, ...]
    rx_matches: tuple[RnicRxMatchProjection, ...] = ()
    schema: str = RNIC_BOOKKEEPING_SCHEMA


@dataclass(frozen=True)
class BypassArtifacts:
    """Bytes covered by the frozen bypass-identity contract.

    Run records and diagnostic command metadata are deliberately absent.
    """

    goal_text: bytes
    goal_binary: bytes
    topology: bytes
    profile: str
    seed: int
    baseline_parameters: tuple[tuple[str, str], ...]
    completion_csv: bytes
    canonical_completion: bytes
    step_results: bytes
    replay_summary: bytes


@dataclass(frozen=True)
class BypassArtifactPaths:
    goal_text: Path
    goal_binary: Path
    topology: Path
    profile: str
    seed: int
    baseline_parameters: tuple[tuple[str, str], ...]
    completion_csv: Path
    canonical_completion: Path
    step_results: Path
    replay_summary: Path


@dataclass(frozen=True)
class BypassArtifactComparison:
    input_matches: tuple[tuple[str, bool], ...]
    behavioral_matches: tuple[tuple[str, bool], ...]

    @property
    def equivalent(self) -> bool:
        return all(match for _, match in self.input_matches) and all(
            match for _, match in self.behavioral_matches
        )

    @property
    def changed_inputs(self) -> tuple[str, ...]:
        return tuple(name for name, match in self.input_matches if not match)

    @property
    def changed_artifacts(self) -> tuple[str, ...]:
        return tuple(name for name, match in self.behavioral_matches if not match)


def _enum_value(cls: type[enum.Enum], value: Any, path: str) -> enum.Enum:
    raw = _string(value, path)
    try:
        return cls(raw)
    except ValueError as error:
        choices = [member.value for member in cls]
        raise ValueError(f"{path}: unknown value {raw!r}; expected one of {choices}") from error


def _choice(value: Any, choices: set[str], path: str) -> str:
    raw = _string(value, path)
    if raw not in choices:
        raise ValueError(f"{path}: unknown value {raw!r}; expected one of {sorted(choices)}")
    return raw


def _sha256(value: Any, path: str) -> str:
    digest = _string(value, path)
    if _SHA256_RE.fullmatch(digest) is None:
        raise ValueError(f"{path}: expected 64 lowercase hexadecimal digits")
    return digest


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def _validate_native_json_value(value: Any, path: str, *, depth: int = 0) -> None:
    if depth >= 32:
        raise ValueError(f"{path}: exceeds the native JSON nesting limit")
    if isinstance(value, dict):
        for name, item in value.items():
            if not isinstance(name, str):
                raise TypeError(f"{path}: object keys must be strings")
            _validate_native_json_string(name, f"{path} key")
            _validate_native_json_value(item, f"{path}.{name}", depth=depth + 1)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_native_json_value(item, f"{path}[{index}]", depth=depth + 1)
        return
    if type(value) is bool:
        return
    if type(value) is int:
        if not 0 <= value <= _UINT64_MAX:
            raise ValueError(f"{path}: expected an unsigned 64-bit integer")
        return
    if isinstance(value, str):
        _validate_native_json_string(value, path)
        return
    raise ValueError(f"{path}: value is outside the native canonical JSON domain")


def _validate_native_json_string(value: str, path: str) -> None:
    if any(
        ord(character) < 0x20
        or ord(character) > 0x7E
        or character in {'"', "\\"}
        for character in value
    ):
        raise ValueError(f"{path}: expected an unescaped printable ASCII string")


def _native_uint(
    value: Any,
    path: str,
    *,
    minimum: int = 0,
    maximum: int = _UINT64_MAX,
) -> int:
    result = _integer(value, path, minimum=minimum)
    if result > maximum:
        raise ValueError(f"{path}: exceeds {maximum}")
    return result


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {name: _freeze_json(item) for name, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _credits(value: Any, path: str) -> dict[str, int]:
    obj = _object(value, path)
    names = {
        "completion_data_credits",
        "completion_header_credits",
        "nonposted_header_credits",
        "posted_data_credits",
        "posted_header_credits",
    }
    _fields(obj, path, required=names)
    return {
        name: _integer(obj[name], f"{path}.{name}", minimum=1)
        for name in sorted(names)
    }


def _analytical_profile(value: Any, path: str) -> dict[str, Any]:
    obj = _object(value, path)
    kind = _choice(
        obj.get("kind"),
        {"disabled", "fixed", "gaussian", "gaussian_tail_mixture"},
        f"{path}.kind",
    )
    fields_by_kind = {
        "disabled": {"kind"},
        "fixed": {"incidence_probability_ppm", "kind", "mean_ps"},
        "gaussian": {
            "incidence_probability_ppm",
            "kind",
            "mean_ps",
            "standard_deviation_ps",
        },
        "gaussian_tail_mixture": {
            "incidence_probability_ppm",
            "kind",
            "mean_ps",
            "standard_deviation_ps",
            "tail_mean_ps",
            "tail_probability_ppm",
            "tail_standard_deviation_ps",
        },
    }
    names = fields_by_kind[kind]
    _fields(obj, path, required=names)
    result: dict[str, Any] = {"kind": kind}
    for name in sorted(names - {"kind"}):
        result[name] = _integer(obj[name], f"{path}.{name}", nonnegative=True)
    for name in names - {"kind", "incidence_probability_ppm", "tail_probability_ppm"}:
        if result[name] > (1 << 63) - 1:
            raise ValueError(f"{path}.{name}: exceeds the signed timestamp domain")
    incidence = result.get("incidence_probability_ppm", 0)
    if incidence > 1_000_000:
        raise ValueError(f"{path}.incidence_probability_ppm: exceeds one million ppm")
    if kind != "disabled" and incidence == 0:
        raise ValueError(f"{path}: active profile requires nonzero incidence")
    if kind in {"gaussian", "gaussian_tail_mixture"} and not result[
        "standard_deviation_ps"
    ]:
        raise ValueError(f"{path}: Gaussian profile requires nonzero deviation")
    if kind == "gaussian_tail_mixture":
        tail_probability = result["tail_probability_ppm"]
        if not 0 < tail_probability < 1_000_000:
            raise ValueError(f"{path}.tail_probability_ppm: must be between zero and one")
        if result["tail_mean_ps"] <= result["mean_ps"]:
            raise ValueError(f"{path}.tail_mean_ps: must exceed the main mean")
        if result["tail_standard_deviation_ps"] == 0:
            raise ValueError(f"{path}: tail mixture requires nonzero tail deviation")
    return result


def _penalties(value: Any, path: str) -> dict[str, Any]:
    obj = _object(value, path)
    names = {"acs", "ddio_miss", "gpu_direct", "iommu", "numa", "switch_path"}
    _fields(obj, path, required=names)
    return {
        name: _analytical_profile(obj[name], f"{path}.{name}")
        for name in sorted(names)
    }


def _path(value: Any, path: str) -> dict[str, Any]:
    obj = _object(value, path)
    enabled = _boolean(obj.get("enabled"), f"{path}.enabled")
    if not enabled:
        _fields(obj, path, required={"enabled", "path_id"})
        return {
            "enabled": False,
            "path_id": _integer(obj["path_id"], f"{path}.path_id", minimum=1),
        }
    _fields(
        obj,
        path,
        required={
            "analytical_penalties",
            "base_latency_ps",
            "enabled",
            "endpoint",
            "path_id",
        },
    )
    base_latency = _integer(
        obj["base_latency_ps"], f"{path}.base_latency_ps", nonnegative=True
    )
    if base_latency > (1 << 63) - 1:
        raise ValueError(f"{path}.base_latency_ps: exceeds the signed timestamp domain")
    return {
        "analytical_penalties": _penalties(
            obj["analytical_penalties"], f"{path}.analytical_penalties"
        ),
        "base_latency_ps": base_latency,
        "enabled": True,
        "endpoint": _choice(
            obj["endpoint"],
            {"mmio_bar", "host_pinned_memory", "gpu_memory", "device_memory"},
            f"{path}.endpoint",
        ),
        "path_id": _integer(obj["path_id"], f"{path}.path_id", minimum=1),
    }


def _latency_profile(value: Any, path: str) -> list[int]:
    values = _array(value, path)
    if len(values) != 1:
        raise ValueError(f"{path}: expected exactly one fixed v1 sample")
    sample = _integer(values[0], f"{path}[0]", nonnegative=True)
    if sample > (1 << 63) - 1:
        raise ValueError(f"{path}[0]: exceeds the signed timestamp domain")
    return [sample]


def _fabric(value: Any, path: str) -> dict[str, Any]:
    obj = _object(value, path)
    names = {
        "analytical_seed",
        "completion_buffer_bytes",
        "completion_buffer_release_latency_ps",
        "completion_overhead_bytes",
        "credit_return_latency_ps",
        "data_credit_unit_bytes",
        "device_to_host_credits",
        "generation",
        "host_store_latency_ps",
        "host_to_device_credits",
        "lane_count",
        "max_outstanding_read_requests",
        "max_payload_size_bytes",
        "max_read_request_size_bytes",
        "max_tlps_per_transaction",
        "paths",
        "posted_write_overhead_bytes",
        "posted_write_visibility_latency_ps",
        "read_completion_boundary_bytes",
        "read_completion_latency_ps",
        "read_request_overhead_bytes",
    }
    _fields(obj, path, required=names, optional={"host_endpoint_id"})
    host_endpoint_id: int | None = None
    if "host_endpoint_id" in obj:
        host_endpoint_id = _native_uint(
            obj["host_endpoint_id"], f"{path}.host_endpoint_id", minimum=1
        )
    paths = [
        _path(item, f"{path}.paths[{index}]")
        for index, item in enumerate(_array(obj["paths"], f"{path}.paths"))
    ]
    if not paths:
        raise ValueError(f"{path}.paths: expected at least one path")
    path_ids = [item["path_id"] for item in paths]
    if path_ids != sorted(path_ids) or len(path_ids) != len(set(path_ids)):
        raise ValueError(f"{path}.paths: expected unique ascending path IDs")
    result = {
        name: _integer(obj[name], f"{path}.{name}", nonnegative=True)
        for name in names
        - {
            "device_to_host_credits",
            "generation",
            "host_store_latency_ps",
            "host_to_device_credits",
            "paths",
            "posted_write_visibility_latency_ps",
            "read_completion_latency_ps",
        }
    }
    result.update(
        {
            "device_to_host_credits": _credits(
                obj["device_to_host_credits"], f"{path}.device_to_host_credits"
            ),
            "generation": _integer(obj["generation"], f"{path}.generation", minimum=1),
            "host_store_latency_ps": _latency_profile(
                obj["host_store_latency_ps"], f"{path}.host_store_latency_ps"
            ),
            "host_to_device_credits": _credits(
                obj["host_to_device_credits"], f"{path}.host_to_device_credits"
            ),
            "paths": paths,
            "posted_write_visibility_latency_ps": _latency_profile(
                obj["posted_write_visibility_latency_ps"],
                f"{path}.posted_write_visibility_latency_ps",
            ),
            "read_completion_latency_ps": _latency_profile(
                obj["read_completion_latency_ps"],
                f"{path}.read_completion_latency_ps",
            ),
        }
    )
    if result["generation"] > 5:
        raise ValueError(f"{path}.generation: expected a value in [1, 5]")
    if result["lane_count"] == 0 or result["lane_count"] > 32 or result["lane_count"] & (
        result["lane_count"] - 1
    ):
        raise ValueError(f"{path}.lane_count: expected a power of two up to 32")
    for name in ("max_payload_size_bytes", "max_read_request_size_bytes"):
        size = result[name]
        if size < 128 or size > 4096 or size & (size - 1):
            raise ValueError(f"{path}.{name}: expected a power of two in [128, 4096]")
    if result["read_completion_boundary_bytes"] not in {64, 128}:
        raise ValueError(f"{path}.read_completion_boundary_bytes: expected 64 or 128")
    for name in (
        "posted_write_overhead_bytes",
        "read_request_overhead_bytes",
        "completion_overhead_bytes",
        "max_outstanding_read_requests",
        "completion_buffer_bytes",
        "max_tlps_per_transaction",
    ):
        if result[name] == 0:
            raise ValueError(f"{path}.{name}: must be positive")
    data_credit_unit = result["data_credit_unit_bytes"]
    if data_credit_unit == 0 or data_credit_unit & (data_credit_unit - 1):
        raise ValueError(f"{path}.data_credit_unit_bytes: expected a power of two")
    for direction in ("host_to_device_credits", "device_to_host_credits"):
        credits = result[direction]
        for credit_name in ("posted_data_credits", "completion_data_credits"):
            if credits[credit_name] * data_credit_unit < result["max_payload_size_bytes"]:
                raise ValueError(
                    f"{path}.{direction}.{credit_name}: cannot hold one MPS payload"
                )
    for name in (
        "credit_return_latency_ps",
        "completion_buffer_release_latency_ps",
    ):
        if result[name] > (1 << 63) - 1:
            raise ValueError(f"{path}.{name}: exceeds the signed timestamp domain")
    if host_endpoint_id is not None:
        result["host_endpoint_id"] = host_endpoint_id
    return result


def _binding(
    value: Any,
    path: str,
    *,
    native_widths: bool = False,
) -> dict[str, int]:
    obj = _object(value, path)
    names = {
        "pcie_completion_ordering_domain",
        "pcie_cq_first_byte_offset",
        "pcie_cq_memory_path_id",
        "pcie_cqe_bytes",
        "pcie_doorbell_record_bytes",
        "pcie_doorbell_record_first_byte_offset",
        "pcie_doorbell_record_path_id",
        "pcie_sq_first_byte_offset",
        "pcie_sq_memory_path_id",
        "pcie_submission_ordering_domain",
        "pcie_uar_doorbell_bytes",
        "pcie_uar_first_byte_offset",
        "pcie_uar_path_id",
        "pcie_wqe_bytes",
    }
    _fields(obj, path, required=names)
    result = {
        name: _integer(obj[name], f"{path}.{name}", nonnegative=True)
        for name in sorted(names)
    }
    for name in names:
        if name.endswith(("_path_id", "_bytes", "_ordering_domain")) and result[
            name
        ] == 0:
            raise ValueError(f"{path}.{name}: must be positive")
        if name.endswith("_first_byte_offset") and result[name] >= 4096:
            raise ValueError(f"{path}.{name}: must be below 4096")
    if native_widths:
        for name in (
            "pcie_cq_memory_path_id",
            "pcie_doorbell_record_path_id",
            "pcie_sq_memory_path_id",
            "pcie_uar_path_id",
        ):
            if result[name] > _UINT32_MAX:
                raise ValueError(f"{path}.{name}: exceeds uint32")
    return result


def _effective_hardware_v1(value: Any, path: str) -> dict[str, Any]:
    obj = _object(value, path)
    _fields(obj, path, required={"dma", "network", "qpc", "schema", "work_queue"})
    schema = _string(obj["schema"], f"{path}.schema")
    if schema != RNIC_EFFECTIVE_HARDWARE_SCHEMA:
        raise ValueError(
            f"{path}.schema: expected {RNIC_EFFECTIVE_HARDWARE_SCHEMA!r}, got {schema!r}"
        )

    dma = _object(obj["dma"], f"{path}.dma")
    dma_enabled = _boolean(dma.get("enabled"), f"{path}.dma.enabled")
    if dma_enabled:
        _fields(
            dma,
            f"{path}.dma",
            required={"enabled", "fabric", "fabric_scope", "work_queue"},
            optional={"fabric_endpoint_id", "gpu_devices"},
        )
        fabric = _fabric(dma["fabric"], f"{path}.dma.fabric")
        fabric_scope = _choice(
            dma["fabric_scope"], {"owned", "shared"}, f"{path}.dma.fabric_scope"
        )
        rnic_fabric_endpoint_id: int | None = None
        if "fabric_endpoint_id" in dma:
            rnic_fabric_endpoint_id = _native_uint(
                dma["fabric_endpoint_id"],
                f"{path}.dma.fabric_endpoint_id",
                minimum=1,
            )
            host_ep = fabric.get("host_endpoint_id")
            if host_ep is None:
                raise ValueError(
                    f"{path}.dma.fabric_endpoint_id: requires fabric.host_endpoint_id"
                )
            if rnic_fabric_endpoint_id == host_ep:
                raise ValueError(
                    f"{path}.dma.fabric_endpoint_id: collides with fabric.host_endpoint_id"
                )
        binding = _binding(dma["work_queue"], f"{path}.dma.work_queue")
        path_by_id = {item["path_id"]: item for item in fabric["paths"]}
        expected_endpoints = {
            "pcie_uar_path_id": "mmio_bar",
            "pcie_doorbell_record_path_id": "host_pinned_memory",
            "pcie_sq_memory_path_id": "host_pinned_memory",
            "pcie_cq_memory_path_id": "host_pinned_memory",
        }
        for field, endpoint in expected_endpoints.items():
            selected = path_by_id.get(binding[field])
            if selected is None or not selected["enabled"] or selected["endpoint"] != endpoint:
                raise ValueError(
                    f"{path}.dma.work_queue.{field}: references an incompatible path"
                )
        dma_value: dict[str, Any] = {
            "enabled": True,
            "fabric": fabric,
            "fabric_scope": fabric_scope,
            "work_queue": binding,
        }
        if rnic_fabric_endpoint_id is not None:
            dma_value["fabric_endpoint_id"] = rnic_fabric_endpoint_id
        if "gpu_devices" in dma:
            dma_value["gpu_devices"] = _gpu_devices(
                dma["gpu_devices"],
                f"{path}.dma.gpu_devices",
                fabric_scope=fabric_scope,
                host_endpoint_id=fabric.get("host_endpoint_id"),
                rnic_fabric_endpoint_id=rnic_fabric_endpoint_id,
                rnic_domains=(
                    binding["pcie_submission_ordering_domain"],
                    binding["pcie_completion_ordering_domain"],
                ),
                paths=path_by_id,
                host_memory=None,
            )
    else:
        _fields(dma, f"{path}.dma", required={"enabled"})
        dma_value = {"enabled": False}

    network_value = _network_module(obj["network"], f"{path}.network")
    qpc_module = _object(obj["qpc"], f"{path}.qpc")
    _fields(qpc_module, f"{path}.qpc", required={"enabled"})
    qpc_value = {
        "enabled": _boolean(qpc_module["enabled"], f"{path}.qpc.enabled")
    }

    work_queue = _object(obj["work_queue"], f"{path}.work_queue")
    queue_fields = {"cq_depth", "scheduler_service_ps", "sq_depth"}
    if qpc_value["enabled"]:
        queue_fields.add("qpc_lookup_service_ps")
    if not dma_enabled:
        queue_fields.update(
            {"cqe_write_service_ps", "doorbell_service_ps", "wqe_fetch_service_ps"}
        )
    _fields(work_queue, f"{path}.work_queue", required=queue_fields)
    queue_value = {
        name: _integer(
            work_queue[name],
            f"{path}.work_queue.{name}",
            nonnegative=name not in {"sq_depth", "cq_depth"},
            minimum=1 if name in {"sq_depth", "cq_depth"} else None,
        )
        for name in sorted(queue_fields)
    }
    for name, item in queue_value.items():
        if name.endswith("_ps") and item > (1 << 63) - 1:
            raise ValueError(
                f"{path}.work_queue.{name}: exceeds the signed timestamp domain"
            )
    return {
        "dma": dma_value,
        "network": network_value,
        "qpc": qpc_value,
        "schema": schema,
        "work_queue": queue_value,
    }


_RX_BYTE_CREDIT_DENOMINATOR = 8_000_000_000_000


def _receive_service_dict(value: Any, path: str) -> dict[str, Any]:
    svc = _object(value, path)
    _fields(
        svc,
        path,
        required={
            "beat_bytes",
            "drain_bps",
            "ingress_bytes",
            "mode",
            "period_ps",
            "phase_ps",
            "ready_semantics",
            "token_capacity_bytes",
        },
    )
    mode = _string(svc["mode"], f"{path}.mode")
    _validate_native_json_string(mode, f"{path}.mode")
    if mode != "serialized_packet_beats":
        raise ValueError(
            f"{path}.mode: expected 'serialized_packet_beats', got {mode!r}"
        )
    ready = _string(svc["ready_semantics"], f"{path}.ready_semantics")
    _validate_native_json_string(ready, f"{path}.ready_semantics")
    if ready != "continuously_ready":
        raise ValueError(
            f"{path}.ready_semantics: unsupported ready semantics {ready!r}"
        )
    beat_bytes = _native_uint(svc["beat_bytes"], f"{path}.beat_bytes", minimum=1)
    drain_bps = _native_uint(svc["drain_bps"], f"{path}.drain_bps", minimum=1)
    ingress_bytes = _native_uint(
        svc["ingress_bytes"], f"{path}.ingress_bytes", minimum=0
    )
    period_ps = _native_uint(
        svc["period_ps"], f"{path}.period_ps", minimum=1, maximum=_INT64_MAX
    )
    phase_ps = _native_uint(
        svc["phase_ps"], f"{path}.phase_ps", minimum=0, maximum=_INT64_MAX
    )
    if phase_ps >= period_ps:
        raise ValueError(f"{path}.phase_ps: must be strictly below period_ps")
    token_capacity_bytes = _native_uint(
        svc["token_capacity_bytes"], f"{path}.token_capacity_bytes", minimum=0
    )
    if token_capacity_bytes < beat_bytes:
        raise ValueError(
            f"{path}.token_capacity_bytes: must hold at least one beat"
        )
    if token_capacity_bytes > _UINT64_MAX // _RX_BYTE_CREDIT_DENOMINATOR:
        raise ValueError(
            f"{path}.token_capacity_bytes: overflows 64-bit credit domain"
        )
    cap = token_capacity_bytes * _RX_BYTE_CREDIT_DENOMINATOR
    if drain_bps > (_UINT64_MAX - cap) // period_ps:
        raise ValueError(
            f"{path}.drain_bps: overflows 64-bit per-period credit refill"
        )
    return {
        "beat_bytes": beat_bytes,
        "drain_bps": drain_bps,
        "ingress_bytes": ingress_bytes,
        "mode": mode,
        "period_ps": period_ps,
        "phase_ps": phase_ps,
        "ready_semantics": ready,
        "token_capacity_bytes": token_capacity_bytes,
    }


def _network_module(value: Any, path: str) -> dict[str, Any]:
    module = _object(value, path)
    _fields(module, path, required={"enabled"}, optional={"receive_service"})
    enabled = _boolean(module["enabled"], f"{path}.enabled")
    result: dict[str, Any] = {"enabled": enabled}
    if "receive_service" in module:
        if not enabled:
            raise ValueError(
                f"{path}.receive_service: requires network.enabled to be true"
            )
        result["receive_service"] = _receive_service_dict(
            module["receive_service"], f"{path}.receive_service"
        )
    return result


def _native_module(value: Any, path: str) -> dict[str, bool]:
    module = _object(value, path)
    _fields(module, path, required={"enabled"})
    return {"enabled": _boolean(module["enabled"], f"{path}.enabled")}


def _validate_native_fabric_widths(fabric: Mapping[str, Any], path: str) -> None:
    if fabric["data_credit_unit_bytes"] > _UINT32_MAX:
        raise ValueError(f"{path}.data_credit_unit_bytes: exceeds uint32")
    for direction in ("host_to_device_credits", "device_to_host_credits"):
        for name, count in fabric[direction].items():
            if count > _UINT32_MAX:
                raise ValueError(f"{path}.{direction}.{name}: exceeds uint32")
    for index, pcie_path in enumerate(fabric["paths"]):
        if pcie_path["path_id"] > _UINT32_MAX:
            raise ValueError(f"{path}.paths[{index}].path_id: exceeds uint32")


def _submission(value: Any, path: str) -> dict[str, Any]:
    obj = _object(value, path)
    names = {
        "cq_consumer_id",
        "cq_consumer_kind",
        "descriptor_queue_allocation_id",
        "descriptor_queue_endpoint",
        "descriptor_writer_id",
        "descriptor_writer_kind",
        "producer_id",
        "producer_kind",
        "producer_shape",
        "queue_endpoint",
        "rnic_requester_id",
        "uar_mapping_owner",
    }
    _fields(obj, path, required=names)
    result: dict[str, Any] = {
        name: _string(obj[name], f"{path}.{name}")
        for name in (
            "cq_consumer_kind",
            "descriptor_queue_endpoint",
            "descriptor_writer_kind",
            "producer_kind",
            "producer_shape",
            "queue_endpoint",
            "uar_mapping_owner",
        )
    }
    for name in ("producer_id", "cq_consumer_id", "rnic_requester_id"):
        result[name] = _native_uint(
            obj[name],
            f"{path}.{name}",
            minimum=1,
            maximum=_UINT32_MAX,
        )
    for name in ("descriptor_writer_id", "descriptor_queue_allocation_id"):
        result[name] = _native_uint(obj[name], f"{path}.{name}")

    shape = result["producer_shape"]
    if shape == "host_cpu_driver":
        valid = (
            result["producer_kind"] == "host_cpu_driver"
            and result["descriptor_writer_kind"] == "none"
            and result["descriptor_writer_id"] == 0
            and result["descriptor_queue_allocation_id"] == 0
            and result["descriptor_queue_endpoint"] == "none"
            and result["queue_endpoint"] == "host_pinned_memory"
            and result["cq_consumer_kind"] == "host_cpu_driver"
            and result["uar_mapping_owner"] == "host_cpu"
        )
        message = "host CPU submission fields are inconsistent"
    elif shape == "cpu_proxy":
        valid = (
            result["producer_kind"] == "cpu_proxy"
            and result["descriptor_writer_kind"] == "gpu"
            and 0 < result["descriptor_writer_id"] <= _UINT32_MAX
            and result["descriptor_queue_allocation_id"] > 0
            and result["descriptor_queue_endpoint"] == "host_pinned_memory"
            and result["queue_endpoint"] == "host_pinned_memory"
            and result["cq_consumer_kind"] == "cpu_proxy"
            and result["uar_mapping_owner"] == "host_cpu"
        )
        message = "CPU-proxy submission fields are inconsistent"
    elif shape == "gpu_initiated":
        valid = (
            result["producer_kind"] == "gpu"
            and result["descriptor_writer_kind"] == "none"
            and result["descriptor_writer_id"] == 0
            and result["descriptor_queue_allocation_id"] == 0
            and result["descriptor_queue_endpoint"] == "none"
            and result["queue_endpoint"] == "gpu_memory"
            and result["cq_consumer_kind"] == "gpu"
            and result["uar_mapping_owner"] == "gpu"
        )
        message = "GPU-initiated submission fields are inconsistent"
    else:
        raise ValueError(f"{path}.producer_shape: unknown producer shape {shape!r}")
    if not valid:
        raise ValueError(f"{path}: {message}")
    return result


def _peer_read_grants(
    value: Any, path: str, *, self_owner_id: int
) -> list[int]:
    raw_grants = _array(value, path)
    if not raw_grants:
        raise ValueError(f"{path}: must be omitted when empty")
    grants: list[int] = []
    previous = 0
    for index, raw_grant in enumerate(raw_grants):
        peer = _native_uint(raw_grant, f"{path}[{index}]", minimum=1)
        if peer == self_owner_id:
            raise ValueError(f"{path}[{index}]: cannot name its own device owner")
        if peer <= previous:
            raise ValueError(f"{path}: must be unique and ascending")
        previous = peer
        grants.append(peer)
    return grants


def _host_memory_registry(
    value: Any,
    path: str,
    *,
    paths: Mapping[int, Mapping[str, Any]],
) -> dict[str, int]:
    registry_obj = _object(value, path)
    registry_names = {
        "mpt_entry_bytes",
        "mpt_first_byte_offset",
        "mtt_entry_bytes",
        "mtt_first_byte_offset",
        "queue_page_list_entry_bytes",
        "queue_page_list_first_byte_offset",
        "translation_path_id",
    }
    _fields(registry_obj, path, required=registry_names)
    registry = {
        name: _native_uint(registry_obj[name], f"{path}.{name}")
        for name in sorted(registry_names)
    }
    for name in (
        "mpt_entry_bytes",
        "mtt_entry_bytes",
        "queue_page_list_entry_bytes",
        "translation_path_id",
    ):
        if registry[name] == 0:
            raise ValueError(f"{path}.{name}: must be positive")
    for name in (
        "mpt_first_byte_offset",
        "mtt_first_byte_offset",
        "queue_page_list_first_byte_offset",
    ):
        if registry[name] >= 4096:
            raise ValueError(f"{path}.{name}: must be below 4096")
    translation_path_id = registry["translation_path_id"]
    if translation_path_id > _UINT32_MAX:
        raise ValueError(f"{path}.translation_path_id: exceeds uint32")
    translation_path = paths.get(translation_path_id)
    if (
        translation_path is None
        or not translation_path["enabled"]
        or translation_path.get("endpoint") != "host_pinned_memory"
    ):
        raise ValueError(f"{path}.translation_path_id: path must be host-pinned")
    return registry


def _allocation_pages(value: Any, path: str) -> dict[str, Any]:
    pages_obj = _object(value, path)
    _fields(
        pages_obj,
        path,
        required={"page_size_bytes", "physical_page_addresses"},
    )
    page_size = _native_uint(
        pages_obj["page_size_bytes"], f"{path}.page_size_bytes"
    )
    if page_size < 4096 or page_size & (page_size - 1):
        raise ValueError(f"{path}.page_size_bytes: invalid page size")
    raw_pages = _array(
        pages_obj["physical_page_addresses"],
        f"{path}.physical_page_addresses",
    )
    if not raw_pages:
        raise ValueError(f"{path}.physical_page_addresses: must not be empty")
    physical_pages = []
    unique_pages = set()
    for page_index, raw_page in enumerate(raw_pages):
        page = _native_uint(
            raw_page,
            f"{path}.physical_page_addresses[{page_index}]",
        )
        if page % page_size or page in unique_pages:
            raise ValueError(
                f"{path}.physical_page_addresses: pages must be aligned and unique"
            )
        unique_pages.add(page)
        physical_pages.append(page)
    return {
        "page_size_bytes": page_size,
        "physical_page_addresses": physical_pages,
    }


def _host_memory(
    value: Any,
    path: str,
    *,
    paths: Mapping[int, Mapping[str, Any]],
    submission: Mapping[str, Any] | None,
    attributed_rnic: bool = False,
) -> dict[str, Any]:
    obj = _object(value, path)
    _fields(
        obj,
        path,
        required={"allocations", "device_owner_id", "enabled", "registry", "work_queue"},
        optional={"peer_read_grants"},
    )
    if not _boolean(obj["enabled"], f"{path}.enabled"):
        raise ValueError(f"{path}: host memory schema must be enabled")
    device_owner_id = _native_uint(
        obj["device_owner_id"], f"{path}.device_owner_id", minimum=1
    )
    peer_grants: list[int] | None = None
    if "peer_read_grants" in obj:
        peer_grants = _peer_read_grants(
            obj["peer_read_grants"],
            f"{path}.peer_read_grants",
            self_owner_id=device_owner_id,
        )

    registry = _host_memory_registry(
        obj["registry"], f"{path}.registry", paths=paths
    )

    binding_path = f"{path}.work_queue"
    binding_obj = _object(obj["work_queue"], binding_path)
    binding_names = {
        "cq_ring_allocation_id",
        "doorbell_record_allocation_id",
        "qpc_context_bytes",
        "qpc_icm_allocation_id",
        "rq_ring_allocation_id",
        "sq_ring_allocation_id",
    }
    _fields(binding_obj, binding_path, required=binding_names)
    binding = {
        name: _native_uint(binding_obj[name], f"{binding_path}.{name}", minimum=1)
        for name in sorted(binding_names)
    }

    allocations_path = f"{path}.allocations"
    raw_allocations = _array(obj["allocations"], allocations_path)
    if not raw_allocations:
        raise ValueError(f"{allocations_path}: must not be empty")
    allocations = []
    object_by_id: dict[int, str] = {}
    owner_by_id: dict[int, int] = {}
    endpoint_by_id: dict[int, str] = {}
    descriptor_queue_count = 0
    previous_id = 0
    expected_owners = {
        "qpc_icm": "queue_pair",
        "sq_ring": "send_queue",
        "rq_ring": "receive_queue",
        "cq_ring": "completion_queue",
        "doorbell_record": "send_queue",
        "data_region": "memory_region",
    }
    if submission is not None:
        expected_owners["descriptor_queue"] = "submission_producer"
    for index, raw_allocation in enumerate(raw_allocations):
        allocation_path = f"{allocations_path}[{index}]"
        allocation_obj = _object(raw_allocation, allocation_path)
        object_kind = _string(
            allocation_obj.get("object_kind"), f"{allocation_path}.object_kind"
        )
        data_region = object_kind == "data_region"
        allocation_names = {
            "allocation_id",
            "device_owner_id",
            "endpoint",
            "length_bytes",
            "object_kind",
            "owner_id",
            "owner_kind",
            "pages",
            "path_id",
            "virtual_address",
        }
        if data_region:
            allocation_names.add("mkey")
        _fields(allocation_obj, allocation_path, required=allocation_names)
        allocation_id = _native_uint(
            allocation_obj["allocation_id"], f"{allocation_path}.allocation_id"
        )
        if allocation_id == 0 or allocation_id <= previous_id:
            raise ValueError(f"{allocations_path}: IDs must be positive and ascending")
        previous_id = allocation_id
        allocation: dict[str, Any] = {
            "allocation_id": allocation_id,
            "device_owner_id": _native_uint(
                allocation_obj["device_owner_id"],
                f"{allocation_path}.device_owner_id",
                minimum=1,
            ),
            "endpoint": _string(
                allocation_obj["endpoint"], f"{allocation_path}.endpoint"
            ),
            "length_bytes": _native_uint(
                allocation_obj["length_bytes"],
                f"{allocation_path}.length_bytes",
                minimum=1,
            ),
            "object_kind": object_kind,
            "owner_id": _native_uint(
                allocation_obj["owner_id"], f"{allocation_path}.owner_id", minimum=1
            ),
            "owner_kind": _string(
                allocation_obj["owner_kind"], f"{allocation_path}.owner_kind"
            ),
            "path_id": _native_uint(
                allocation_obj["path_id"], f"{allocation_path}.path_id", minimum=1
            ),
            "virtual_address": allocation_obj["virtual_address"],
        }
        if data_region:
            allocation["mkey"] = _native_uint(
                allocation_obj["mkey"], f"{allocation_path}.mkey", minimum=1
            )
        if expected_owners.get(object_kind) != allocation["owner_kind"]:
            raise ValueError(f"{allocation_path}: object and owner kinds are incompatible")
        endpoint = allocation["endpoint"]
        if endpoint not in {"host_pinned_memory", "gpu_memory"}:
            raise ValueError(f"{allocation_path}.endpoint: incompatible allocation endpoint")
        if endpoint == "gpu_memory" and attributed_rnic:
            raise ValueError(
                f"{allocation_path}.endpoint: endpoint-attributed RNIC cannot own GPU memory"
            )
        if object_kind == "qpc_icm" and endpoint != "host_pinned_memory":
            raise ValueError(f"{allocation_path}: QPC ICM must be host-pinned")
        path_id = allocation["path_id"]
        if path_id > _UINT32_MAX:
            raise ValueError(f"{allocation_path}.path_id: exceeds uint32")
        selected_path = paths.get(path_id)
        if (
            selected_path is None
            or not selected_path["enabled"]
            or selected_path.get("endpoint") != endpoint
        ):
            raise ValueError(f"{allocation_path}.path_id: incompatible allocation path")

        allocation["pages"] = _allocation_pages(
            allocation_obj["pages"], f"{allocation_path}.pages"
        )
        object_by_id[allocation_id] = object_kind
        owner_by_id[allocation_id] = allocation["owner_id"]
        endpoint_by_id[allocation_id] = endpoint
        descriptor_queue_count += int(object_kind == "descriptor_queue")
        allocations.append(allocation)

    expected_binding_kinds = {
        "qpc_icm_allocation_id": "qpc_icm",
        "sq_ring_allocation_id": "sq_ring",
        "rq_ring_allocation_id": "rq_ring",
        "cq_ring_allocation_id": "cq_ring",
        "doorbell_record_allocation_id": "doorbell_record",
    }
    for field, expected_kind in expected_binding_kinds.items():
        allocation_id = binding[field]
        if object_by_id.get(allocation_id) != expected_kind:
            raise ValueError(f"{binding_path}.{field}: missing or mistyped allocation")
        if (
            submission is not None
            and expected_kind not in {"qpc_icm", "rq_ring"}
            and endpoint_by_id[allocation_id] != submission["queue_endpoint"]
        ):
            raise ValueError(f"{binding_path}.{field}: disagrees with submission endpoint")

    if submission is not None and submission["producer_shape"] == "cpu_proxy":
        descriptor_id = submission["descriptor_queue_allocation_id"]
        descriptor_valid = (
            descriptor_queue_count == 1
            and object_by_id.get(descriptor_id) == "descriptor_queue"
            and owner_by_id.get(descriptor_id) == submission["descriptor_writer_id"]
            and endpoint_by_id.get(descriptor_id) == "host_pinned_memory"
        )
        if not descriptor_valid:
            raise ValueError(f"{path}: CPU-proxy descriptor allocation is incompatible")
    elif submission is not None and descriptor_queue_count != 0:
        raise ValueError(f"{path}: non-proxy submission cannot carry a descriptor queue")

    result: dict[str, Any] = {
        "allocations": allocations,
        "device_owner_id": device_owner_id,
        "enabled": True,
        "registry": registry,
        "work_queue": binding,
    }
    if peer_grants is not None:
        result["peer_read_grants"] = peer_grants
    return result


def _gpu_devices(
    value: Any,
    path: str,
    *,
    fabric_scope: str,
    host_endpoint_id: int | None,
    rnic_fabric_endpoint_id: int | None,
    rnic_domains: tuple[int, int],
    paths: Mapping[int, Mapping[str, Any]],
    host_memory: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if fabric_scope != "shared":
        raise ValueError(f"{path}: requires a shared PCIe fabric scope")
    if host_endpoint_id is None:
        raise ValueError(f"{path}: requires fabric.host_endpoint_id")
    raw_devices = _array(value, path)
    if not raw_devices:
        raise ValueError(f"{path}: must be omitted when no GPU is attached")
    claimed_endpoints: set[int] = {host_endpoint_id}
    if rnic_fabric_endpoint_id is not None:
        claimed_endpoints.add(rnic_fabric_endpoint_id)
    claimed_domains: set[int] = {rnic_domains[0], rnic_domains[1]}
    shared_owners: set[int] = set()
    shared_allocations: set[int] = set()
    if host_memory is not None:
        shared_owners.add(int(host_memory["device_owner_id"]))
        shared_allocations.update(
            int(item["allocation_id"]) for item in host_memory["allocations"]
        )

    devices: list[dict[str, Any]] = []
    previous_endpoint_id = 0
    for index, raw_gpu in enumerate(raw_devices):
        gpu_path = f"{path}[{index}]"
        gpu_obj = _object(raw_gpu, gpu_path)
        _fields(
            gpu_obj,
            gpu_path,
            required={
                "endpoint_id",
                "gpu_id",
                "memory",
                "ordering_domain",
                "requester_id",
            },
            optional={"peer_route"},
        )
        peer_route: str | None = None
        if "peer_route" in gpu_obj:
            peer_route = _choice(
                gpu_obj["peer_route"],
                {"pcie_switch_p2p", "dedicated_scale_up_port"},
                f"{gpu_path}.peer_route",
            )
        gpu_id = _native_uint(gpu_obj["gpu_id"], f"{gpu_path}.gpu_id", minimum=1)
        requester_id = _native_uint(
            gpu_obj["requester_id"],
            f"{gpu_path}.requester_id",
            minimum=1,
            maximum=_UINT32_MAX,
        )
        endpoint_id = _native_uint(
            gpu_obj["endpoint_id"], f"{gpu_path}.endpoint_id", minimum=1
        )
        if endpoint_id <= previous_endpoint_id:
            raise ValueError(
                f"{path}: must be sorted by unique ascending endpoint_id"
            )
        previous_endpoint_id = endpoint_id
        if endpoint_id in claimed_endpoints:
            raise ValueError(
                f"{gpu_path}.endpoint_id: collides with another fabric endpoint"
            )
        claimed_endpoints.add(endpoint_id)
        ordering_domain = _native_uint(
            gpu_obj["ordering_domain"],
            f"{gpu_path}.ordering_domain",
            minimum=1,
        )
        if ordering_domain in claimed_domains:
            raise ValueError(
                f"{gpu_path}.ordering_domain: collides with another claimed domain"
            )
        claimed_domains.add(ordering_domain)

        memory_path = f"{gpu_path}.memory"
        memory_obj = _object(gpu_obj["memory"], memory_path)
        memory_enabled = _boolean(
            memory_obj.get("enabled"), f"{memory_path}.enabled"
        )
        if not memory_enabled:
            _fields(memory_obj, memory_path, required={"enabled"})
            nomem_entry: dict[str, Any] = {
                "endpoint_id": endpoint_id,
                "gpu_id": gpu_id,
                "memory": {"enabled": False},
                "ordering_domain": ordering_domain,
                "requester_id": requester_id,
            }
            if peer_route is not None:
                nomem_entry["peer_route"] = peer_route
            devices.append(nomem_entry)
            continue

        _fields(
            memory_obj,
            memory_path,
            required={
                "allocations",
                "device_owner_id",
                "enabled",
                "memory_scope",
                "registry",
            },
            optional={"peer_read_grants"},
        )
        gpu_owner_id = _native_uint(
            memory_obj["device_owner_id"],
            f"{memory_path}.device_owner_id",
            minimum=1,
        )
        memory_scope = _choice(
            memory_obj["memory_scope"],
            {"owned", "shared"},
            f"{memory_path}.memory_scope",
        )
        gpu_registry = _host_memory_registry(
            memory_obj["registry"],
            f"{memory_path}.registry",
            paths=paths,
        )
        gpu_grants: list[int] | None = None
        if "peer_read_grants" in memory_obj:
            gpu_grants = _peer_read_grants(
                memory_obj["peer_read_grants"],
                f"{memory_path}.peer_read_grants",
                self_owner_id=gpu_owner_id,
            )

        allocs_path = f"{memory_path}.allocations"
        raw_allocs = _array(memory_obj["allocations"], allocs_path)
        if not raw_allocs:
            raise ValueError(f"{allocs_path}: must not be empty")
        gpu_allocs: list[dict[str, Any]] = []
        previous_alloc_id = 0
        local_alloc_ids: list[int] = []
        for alloc_idx, raw_alloc in enumerate(raw_allocs):
            alloc_path = f"{allocs_path}[{alloc_idx}]"
            alloc_obj = _object(raw_alloc, alloc_path)
            _fields(
                alloc_obj,
                alloc_path,
                required={
                    "allocation_id",
                    "device_owner_id",
                    "endpoint",
                    "length_bytes",
                    "mkey",
                    "object_kind",
                    "owner_id",
                    "owner_kind",
                    "pages",
                    "path_id",
                    "virtual_address",
                },
            )
            alloc_id = _native_uint(
                alloc_obj["allocation_id"], f"{alloc_path}.allocation_id"
            )
            if alloc_id == 0 or alloc_id <= previous_alloc_id:
                raise ValueError(
                    f"{allocs_path}: IDs must be positive and ascending"
                )
            previous_alloc_id = alloc_id
            local_alloc_ids.append(alloc_id)
            alloc_device_owner = _native_uint(
                alloc_obj["device_owner_id"],
                f"{alloc_path}.device_owner_id",
                minimum=1,
            )
            if alloc_device_owner != gpu_owner_id:
                raise ValueError(
                    f"{alloc_path}.device_owner_id: must match GPU memory device_owner_id"
                )
            length_bytes = _native_uint(
                alloc_obj["length_bytes"],
                f"{alloc_path}.length_bytes",
                minimum=1,
            )
            virtual_address = _native_uint(
                alloc_obj["virtual_address"],
                f"{alloc_path}.virtual_address",
            )
            object_kind = _string(
                alloc_obj["object_kind"], f"{alloc_path}.object_kind"
            )
            owner_kind = _string(
                alloc_obj["owner_kind"], f"{alloc_path}.owner_kind"
            )
            if object_kind != "data_region" or owner_kind != "memory_region":
                raise ValueError(
                    f"{alloc_path}: GPU memory accepts data_region allocations only"
                )
            mkey = _native_uint(alloc_obj["mkey"], f"{alloc_path}.mkey", minimum=1)
            owner_id = _native_uint(
                alloc_obj["owner_id"], f"{alloc_path}.owner_id", minimum=1
            )
            if owner_id != mkey:
                raise ValueError(f"{alloc_path}.owner_id: must equal mkey")
            endpoint = _string(alloc_obj["endpoint"], f"{alloc_path}.endpoint")
            if endpoint not in {"host_pinned_memory", "gpu_memory"}:
                raise ValueError(
                    f"{alloc_path}.endpoint: incompatible allocation endpoint"
                )
            path_id = _native_uint(
                alloc_obj["path_id"],
                f"{alloc_path}.path_id",
                minimum=1,
                maximum=_UINT32_MAX,
            )
            selected_path = paths.get(path_id)
            if (
                selected_path is None
                or not selected_path["enabled"]
                or selected_path.get("endpoint") != endpoint
            ):
                raise ValueError(
                    f"{alloc_path}.path_id: incompatible allocation path"
                )
            pages = _allocation_pages(alloc_obj["pages"], f"{alloc_path}.pages")
            gpu_allocs.append(
                {
                    "allocation_id": alloc_id,
                    "device_owner_id": alloc_device_owner,
                    "endpoint": endpoint,
                    "length_bytes": length_bytes,
                    "mkey": mkey,
                    "object_kind": object_kind,
                    "owner_id": owner_id,
                    "owner_kind": owner_kind,
                    "pages": pages,
                    "path_id": path_id,
                    "virtual_address": virtual_address,
                }
            )

        if memory_scope == "shared":
            if host_memory is None:
                raise ValueError(
                    f"{memory_path}.memory_scope: shared requires RNIC host_memory"
                )
            if gpu_registry != host_memory["registry"]:
                raise ValueError(
                    f"{memory_path}.registry: shared GPU registry disagrees with RNIC"
                )
            if gpu_owner_id in shared_owners:
                raise ValueError(
                    f"{memory_path}.device_owner_id: collides in shared registry"
                )
            shared_owners.add(gpu_owner_id)
            for alloc_id in local_alloc_ids:
                if alloc_id in shared_allocations:
                    raise ValueError(
                        f"{allocs_path}: allocation_id {alloc_id} collides in shared registry"
                    )
                shared_allocations.add(alloc_id)

        gpu_memory: dict[str, Any] = {
            "allocations": gpu_allocs,
            "device_owner_id": gpu_owner_id,
            "enabled": True,
            "memory_scope": memory_scope,
            "registry": gpu_registry,
        }
        if gpu_grants is not None:
            gpu_memory["peer_read_grants"] = gpu_grants
        gpu_entry: dict[str, Any] = {
            "endpoint_id": endpoint_id,
            "gpu_id": gpu_id,
            "memory": gpu_memory,
            "ordering_domain": ordering_domain,
            "requester_id": requester_id,
        }
        if peer_route is not None:
            gpu_entry["peer_route"] = peer_route
        devices.append(gpu_entry)
    return devices


def _effective_hardware_v2_v3(value: Any, path: str) -> dict[str, Any]:
    _validate_native_json_value(value, path)
    obj = _object(value, path)
    if len(_canonical_json(obj)) > 1 << 20:
        raise ValueError(f"{path}: exceeds the native one-MiB byte limit")
    schema = _string(obj.get("schema"), f"{path}.schema")
    submission_schema = schema == RNIC_EFFECTIVE_HARDWARE_SUBMISSION_SCHEMA
    if not submission_schema and schema != RNIC_EFFECTIVE_HARDWARE_HOST_MEMORY_SCHEMA:
        raise ValueError(f"{path}.schema: unsupported effective-hardware schema {schema!r}")
    root_fields = {"dma", "host_memory", "network", "qpc", "schema", "work_queue"}
    if submission_schema:
        root_fields.add("submission")
    _fields(obj, path, required=root_fields)
    network = _network_module(obj["network"], f"{path}.network")
    qpc = _native_module(obj["qpc"], f"{path}.qpc")
    submission = (
        _submission(obj["submission"], f"{path}.submission")
        if submission_schema
        else None
    )

    dma_path = f"{path}.dma"
    dma_obj = _object(obj["dma"], dma_path)
    dma_enabled = _boolean(dma_obj.get("enabled"), f"{dma_path}.enabled")
    rnic_fabric_endpoint_id: int | None = None
    rnic_domains = (0, 0)
    fabric_scope = "owned"
    fabric: dict[str, Any] = {}
    if dma_enabled:
        _fields(
            dma_obj,
            dma_path,
            required={"enabled", "fabric", "fabric_scope", "work_queue"},
            optional={"fabric_endpoint_id", "gpu_devices"},
        )
        fabric = _fabric(dma_obj["fabric"], f"{dma_path}.fabric")
        _validate_native_fabric_widths(fabric, f"{dma_path}.fabric")
        fabric_scope = _choice(
            dma_obj["fabric_scope"], {"owned", "shared"}, f"{dma_path}.fabric_scope"
        )
        if "fabric_endpoint_id" in dma_obj:
            rnic_fabric_endpoint_id = _native_uint(
                dma_obj["fabric_endpoint_id"],
                f"{dma_path}.fabric_endpoint_id",
                minimum=1,
            )
            host_ep = fabric.get("host_endpoint_id")
            if host_ep is None:
                raise ValueError(
                    f"{dma_path}.fabric_endpoint_id: requires fabric.host_endpoint_id"
                )
            if rnic_fabric_endpoint_id == host_ep:
                raise ValueError(
                    f"{dma_path}.fabric_endpoint_id: collides with fabric.host_endpoint_id"
                )
        queue_endpoint = (
            submission["queue_endpoint"] if submission is not None else "host_pinned_memory"
        )
        binding = _binding(
            dma_obj["work_queue"],
            f"{dma_path}.work_queue",
            native_widths=True,
        )
        rnic_domains = (
            binding["pcie_submission_ordering_domain"],
            binding["pcie_completion_ordering_domain"],
        )
        path_by_id = {item["path_id"]: item for item in fabric["paths"]}
        expected_endpoints = {
            "pcie_uar_path_id": "mmio_bar",
            "pcie_doorbell_record_path_id": queue_endpoint,
            "pcie_sq_memory_path_id": queue_endpoint,
            "pcie_cq_memory_path_id": queue_endpoint,
        }
        for field, endpoint in expected_endpoints.items():
            selected = path_by_id.get(binding[field])
            if selected is None or not selected["enabled"] or selected.get("endpoint") != endpoint:
                raise ValueError(f"{dma_path}.work_queue.{field}: incompatible path")
        dma: dict[str, Any] = {
            "enabled": True,
            "fabric": fabric,
            "fabric_scope": fabric_scope,
            "work_queue": binding,
        }
        if rnic_fabric_endpoint_id is not None:
            dma["fabric_endpoint_id"] = rnic_fabric_endpoint_id
    else:
        _fields(dma_obj, dma_path, required={"enabled"})
        dma = {"enabled": False}
        path_by_id = {}
    if not dma_enabled or not qpc["enabled"]:
        raise ValueError(f"{path}.host_memory: requires DMA and QPC")
    host_memory = _host_memory(
        obj["host_memory"],
        f"{path}.host_memory",
        paths=path_by_id,
        submission=submission,
        attributed_rnic=rnic_fabric_endpoint_id is not None,
    )
    if dma_enabled and "gpu_devices" in dma_obj:
        dma["gpu_devices"] = _gpu_devices(
            dma_obj["gpu_devices"],
            f"{dma_path}.gpu_devices",
            fabric_scope=fabric_scope,
            host_endpoint_id=fabric.get("host_endpoint_id"),
            rnic_fabric_endpoint_id=rnic_fabric_endpoint_id,
            rnic_domains=rnic_domains,
            paths=path_by_id,
            host_memory=host_memory,
        )

    queue_path = f"{path}.work_queue"
    queue_obj = _object(obj["work_queue"], queue_path)
    queue_fields = {"cq_depth", "qpc_lookup_service_ps", "scheduler_service_ps", "sq_depth"}
    _fields(queue_obj, queue_path, required=queue_fields)
    queue = {
        name: _native_uint(
            queue_obj[name],
            f"{queue_path}.{name}",
            minimum=1 if name in {"sq_depth", "cq_depth"} else 0,
        )
        for name in sorted(queue_fields)
    }
    for name, item in queue.items():
        if name.endswith("_ps") and item > _INT64_MAX:
            raise ValueError(f"{queue_path}.{name}: exceeds the signed timestamp domain")
    result = {
        "dma": dma,
        "host_memory": host_memory,
        "network": network,
        "qpc": qpc,
        "schema": schema,
        "work_queue": queue,
    }
    if submission is not None:
        result["submission"] = submission
    return result


def _effective_hardware(value: Any, path: str) -> dict[str, Any]:
    schema = value.get("schema") if isinstance(value, dict) else None
    if schema == RNIC_EFFECTIVE_HARDWARE_HOST_MEMORY_SCHEMA or schema == (
        RNIC_EFFECTIVE_HARDWARE_SUBMISSION_SCHEMA
    ):
        return _effective_hardware_v2_v3(value, path)
    return _effective_hardware_v1(value, path)


def validate_effective_hardware_config(
    value: Any,
) -> tuple[Mapping[str, Any], str]:
    """Validate canonical effective-hardware JSON and return frozen dict + SHA-256."""

    _validate_native_json_value(value, "effective_hardware")
    parsed = _effective_hardware(value, "effective_hardware")
    digest = hashlib.sha256(_canonical_json(parsed)).hexdigest()
    return _freeze_json(parsed), digest


def _config_identity(
    obj: Mapping[str, Any], path: str
) -> tuple[str, RnicHardwareMode, RnicWqeAuthority, str, str | None]:
    session_id = _string(obj["session_id"], f"{path}.session_id")
    mode = _enum_value(RnicHardwareMode, obj["hardware_mode"], f"{path}.hardware_mode")
    authority = _enum_value(
        RnicWqeAuthority, obj["authority"], f"{path}.authority"
    )
    transport_policy = _string(obj["transport_policy"], f"{path}.transport_policy")
    digest = None
    if obj["hardware_config_sha256"] is not None:
        digest = _sha256(obj["hardware_config_sha256"], f"{path}.hardware_config_sha256")
    if mode is RnicHardwareMode.STRUCTURAL:
        if authority is not RnicWqeAuthority.NATIVE or digest is None:
            raise ValueError(f"{path}: structural mode requires native authority and hash")
    elif authority is not RnicWqeAuthority.ATLAHS_LEDGER or digest is not None:
        raise ValueError(f"{path}: bypass mode requires AtlahsWqeLedger and no hash")
    return session_id, mode, authority, transport_policy, digest


def rnic_session_config_from_json(value: Any) -> RnicSessionConfigRecord:
    """Parse and validate one strict RNIC session configuration record."""

    path = "rnic_session_config"
    obj = _object(value, path)
    _fields(
        obj,
        path,
        required={
            "authority",
            "effective_hardware",
            "hardware_config_sha256",
            "hardware_mode",
            "schema",
            "session_id",
            "transport_policy",
        },
    )
    schema = _string(obj["schema"], f"{path}.schema")
    if schema != RNIC_SESSION_CONFIG_SCHEMA:
        raise ValueError(
            f"{path}.schema: expected {RNIC_SESSION_CONFIG_SCHEMA!r}, got {schema!r}"
        )
    session_id, mode, authority, policy, digest = _config_identity(obj, path)
    effective = None
    if obj["effective_hardware"] is not None:
        effective = _effective_hardware(
            obj["effective_hardware"], f"{path}.effective_hardware"
        )
    if mode is RnicHardwareMode.STRUCTURAL:
        if effective is None:
            raise ValueError(f"{path}.effective_hardware: required in structural mode")
        actual = hashlib.sha256(_canonical_json(effective)).hexdigest()
        if digest != actual:
            raise ValueError(f"{path}.hardware_config_sha256: digest mismatch")
    elif effective is not None:
        raise ValueError(f"{path}.effective_hardware: must be null in bypass mode")
    return RnicSessionConfigRecord(
        session_id,
        mode,
        authority,
        policy,
        digest,
        _freeze_json(effective) if effective is not None else None,
    )


def _authority_counters(value: Any, path: str) -> RnicAuthorityCounters:
    obj = _object(value, path)
    names = {
        "native_session_constructed",
        "legacy_ledger_constructed",
        "native_posts",
        "legacy_mutations",
    }
    _fields(obj, path, required=names)
    values = {
        name: _integer(obj[name], f"{path}.{name}", nonnegative=True)
        for name in names
    }
    return RnicAuthorityCounters(**values)


def _wqe_key(value: Any, path: str) -> RnicWqeProjectionKey:
    obj = _object(value, path)
    _fields(
        obj,
        path,
        required={"endpoint", "post_sequence", "session_id", "wq_id", "wq_kind"},
    )
    return RnicWqeProjectionKey(
        session_id=_string(obj["session_id"], f"{path}.session_id"),
        endpoint=_integer(obj["endpoint"], f"{path}.endpoint", nonnegative=True),
        wq_kind=_choice(
            obj["wq_kind"], {"send", "receive", "shared_receive"}, f"{path}.wq_kind"
        ),
        wq_id=_integer(obj["wq_id"], f"{path}.wq_id", minimum=1),
        post_sequence=_integer(
            obj["post_sequence"], f"{path}.post_sequence", minimum=1
        ),
    )


def _timeline(value: Any, path: str) -> RnicWqeTimeline:
    obj = _object(value, path)
    _fields(obj, path, required=_WQE_TIMELINE_FIELDS)
    values = {
        name: _optional_integer(obj[name], f"{path}.{name}", nonnegative=True)
        for name in _WQE_TIMELINE_FIELDS - {"posted_at_ps"}
    }
    values["posted_at_ps"] = _integer(
        obj["posted_at_ps"], f"{path}.posted_at_ps", nonnegative=True
    )
    timeline = RnicWqeTimeline(**values)
    ordered = (
        timeline.doorbelled_at_ps,
        timeline.doorbell_seen_at_ps,
        timeline.wqe_fetch_begin_at_ps,
        timeline.wqe_fetch_end_at_ps,
        timeline.qpc_ready_at_ps,
        timeline.admitted_at_ps,
        timeline.network_accepted_at_ps,
        timeline.first_packet_at_ps,
        timeline.last_packet_at_ps,
        timeline.network_outcome_at_ps,
        timeline.transport_retired_at_ps,
        timeline.cqe_visible_at_ps,
        timeline.polled_at_ps,
        timeline.sq_reclaimed_at_ps,
    )
    previous = timeline.posted_at_ps
    for timestamp in ordered:
        if timestamp is None:
            continue
        if timestamp < previous:
            raise ValueError(f"{path}: timestamps must be monotonic")
        previous = timestamp
    if (timeline.first_packet_at_ps is None) != (timeline.last_packet_at_ps is None):
        raise ValueError(f"{path}: first and last packet timestamps must appear together")
    if timeline.first_packet_at_ps is not None and timeline.network_accepted_at_ps is None:
        raise ValueError(f"{path}: packet timestamps require network acceptance")
    return timeline


def _wqe(value: Any, path: str) -> RnicWqeProjectionRecord:
    obj = _object(value, path)
    names = {
        "completion_status",
        "cq_consume_sequence",
        "cq_id",
        "cq_producer_index",
        "cqe_sequence",
        "destination",
        "flow_id",
        "flow_tag",
        "key",
        "opcode",
        "payload_bytes",
        "qpn",
        "signaled",
        "source",
        "state",
        "timeline",
        "transport_kind",
        "transport_object_id",
        "wqe_id",
        "wr_id",
    }
    _fields(obj, path, required=names)
    completion_status = _optional_string(
        obj["completion_status"], f"{path}.completion_status"
    )
    if completion_status is not None:
        completion_status = _choice(
            completion_status,
            {"success", "transport_error", "network_rejected"},
            f"{path}.completion_status",
        )
    record = RnicWqeProjectionRecord(
        key=_wqe_key(obj["key"], f"{path}.key"),
        wqe_id=_integer(obj["wqe_id"], f"{path}.wqe_id", minimum=1),
        wr_id=_optional_integer(obj["wr_id"], f"{path}.wr_id", nonnegative=True),
        flow_id=_integer(obj["flow_id"], f"{path}.flow_id", nonnegative=True),
        flow_tag=_integer(obj["flow_tag"], f"{path}.flow_tag", nonnegative=True),
        source=_integer(obj["source"], f"{path}.source", nonnegative=True),
        destination=_integer(
            obj["destination"], f"{path}.destination", nonnegative=True
        ),
        payload_bytes=_integer(
            obj["payload_bytes"], f"{path}.payload_bytes", nonnegative=True
        ),
        qpn=_optional_integer(obj["qpn"], f"{path}.qpn", minimum=1),
        signaled=_boolean(obj["signaled"], f"{path}.signaled"),
        opcode=_choice(obj["opcode"], {"send"}, f"{path}.opcode"),
        timeline=_timeline(obj["timeline"], f"{path}.timeline"),
        state=_choice(
            obj["state"],
            {
                "posted",
                "doorbelled",
                "in_flight",
                "awaiting_ordered_retirement",
                "retired_unsignaled",
                "completion_pending",
                "cqe_visible",
                "reclaimed",
                "completed",
                "error",
            },
            f"{path}.state",
        ),
        completion_status=completion_status,
        cq_id=_integer(obj["cq_id"], f"{path}.cq_id", minimum=1),
        cqe_sequence=_optional_integer(
            obj["cqe_sequence"], f"{path}.cqe_sequence", minimum=1
        ),
        cq_producer_index=_optional_integer(
            obj["cq_producer_index"], f"{path}.cq_producer_index", nonnegative=True
        ),
        cq_consume_sequence=_optional_integer(
            obj["cq_consume_sequence"], f"{path}.cq_consume_sequence", minimum=1
        ),
        transport_kind=_string(obj["transport_kind"], f"{path}.transport_kind"),
        transport_object_id=_integer(
            obj["transport_object_id"], f"{path}.transport_object_id", nonnegative=True
        ),
    )
    if record.key.session_id.strip() == "" or record.key.endpoint != record.source:
        raise ValueError(f"{path}.key: stable key disagrees with WQE fields")
    if (record.transport_kind == "none") != (record.transport_object_id == 0):
        raise ValueError(f"{path}: transport kind none must match object ID zero")
    cqe_presence = {
        record.cqe_sequence is not None,
        record.cq_producer_index is not None,
        record.cq_consume_sequence is not None,
    }
    if len(cqe_presence) != 1:
        raise ValueError(f"{path}: CQ sequence fields must be present together")
    has_cqe = record.cqe_sequence is not None
    requires_cqe = record.signaled or record.completion_status != "success"
    if has_cqe != requires_cqe:
        raise ValueError(f"{path}: signaling and status must match CQ sequence presence")
    if (record.timeline.cqe_visible_at_ps is not None) != requires_cqe or (
        record.timeline.polled_at_ps is not None
    ) != requires_cqe:
        raise ValueError(f"{path}: signaling and status must match the CQ timeline")
    if has_cqe and record.cqe_sequence != record.cq_consume_sequence:
        raise ValueError(f"{path}: CQ post and consume sequences must match")
    if record.completion_status is None:
        raise ValueError(f"{path}: terminal WQE requires a completion status")
    if (
        record.timeline.network_outcome_at_ps is None
        or record.timeline.transport_retired_at_ps is None
    ):
        raise ValueError(f"{path}: terminal WQE requires outcome and retirement")
    return record


def _completion(value: Any, path: str) -> RnicCompletionProjection:
    obj = _object(value, path)
    names = {
        "completion_time_ps",
        "cq_consume_sequence",
        "cq_id",
        "cq_post_sequence",
        "destination",
        "fct_ps",
        "flow_id",
        "payload_bytes",
        "profile",
        "rq_id",
        "source",
        "sq_dispatch_sequence",
        "sq_id",
        "sq_post_sequence",
        "start_time_ps",
        "tag",
        "transport_kind",
        "transport_object_id",
        "wqe_id",
    }
    _fields(obj, path, required=names)
    record = RnicCompletionProjection(
        profile=_string(obj["profile"], f"{path}.profile"),
        flow_id=_integer(obj["flow_id"], f"{path}.flow_id", nonnegative=True),
        source=_integer(obj["source"], f"{path}.source", nonnegative=True),
        destination=_integer(
            obj["destination"], f"{path}.destination", nonnegative=True
        ),
        tag=_integer(obj["tag"], f"{path}.tag", nonnegative=True),
        payload_bytes=_integer(
            obj["payload_bytes"], f"{path}.payload_bytes", nonnegative=True
        ),
        start_time_ps=_integer(
            obj["start_time_ps"], f"{path}.start_time_ps", nonnegative=True
        ),
        completion_time_ps=_integer(
            obj["completion_time_ps"],
            f"{path}.completion_time_ps",
            nonnegative=True,
        ),
        fct_ps=_integer(obj["fct_ps"], f"{path}.fct_ps", nonnegative=True),
        wqe_id=_optional_integer(obj["wqe_id"], f"{path}.wqe_id", minimum=1),
        sq_id=_optional_integer(obj["sq_id"], f"{path}.sq_id", minimum=1),
        rq_id=_optional_integer(obj["rq_id"], f"{path}.rq_id", minimum=1),
        cq_id=_optional_integer(obj["cq_id"], f"{path}.cq_id", minimum=1),
        sq_post_sequence=_optional_integer(
            obj["sq_post_sequence"], f"{path}.sq_post_sequence", minimum=1
        ),
        sq_dispatch_sequence=_optional_integer(
            obj["sq_dispatch_sequence"], f"{path}.sq_dispatch_sequence", minimum=1
        ),
        cq_post_sequence=_optional_integer(
            obj["cq_post_sequence"], f"{path}.cq_post_sequence", minimum=1
        ),
        cq_consume_sequence=_optional_integer(
            obj["cq_consume_sequence"], f"{path}.cq_consume_sequence", minimum=1
        ),
        transport_kind=_optional_string(
            obj["transport_kind"], f"{path}.transport_kind"
        ),
        transport_object_id=_optional_integer(
            obj["transport_object_id"],
            f"{path}.transport_object_id",
            nonnegative=True,
        ),
    )
    if (
        record.completion_time_ps < record.start_time_ps
        or record.fct_ps != record.completion_time_ps - record.start_time_ps
    ):
        raise ValueError(f"{path}: FCT does not match completion minus start")
    return record


def _validate_projection_set(
    *,
    path: str,
    session_id: str,
    mode: RnicHardwareMode,
    policy: str,
    wqes: tuple[RnicWqeProjectionRecord, ...],
    completions: tuple[RnicCompletionProjection, ...] | None,
) -> None:
    keys = [wqe.key for wqe in wqes]
    ids = [wqe.wqe_id for wqe in wqes]
    if len(keys) != len(set(keys)) or len(ids) != len(set(ids)):
        raise ValueError(f"{path}.wqes: duplicate stable key or WQE ID")
    if any(wqe.key.session_id != session_id or wqe.key.wq_kind != "send" for wqe in wqes):
        raise ValueError(f"{path}.wqes: key does not belong to the session send queue")
    if mode is RnicHardwareMode.STRUCTURAL and any(wqe.qpn is None for wqe in wqes):
        raise ValueError(f"{path}.wqes: structural WQE requires a QP identity")
    if any(
        (
            (wqe.signaled or wqe.completion_status != "success")
            and wqe.state != "completed"
        )
        or (
            not wqe.signaled
            and wqe.completion_status == "success"
            and wqe.state != "reclaimed"
        )
        for wqe in wqes
    ):
        raise ValueError(f"{path}.wqes: result contains a nonterminal WQE state")
    cqe_sequences = [
        (wqe.cq_id, wqe.cqe_sequence)
        for wqe in wqes
        if wqe.cqe_sequence is not None
    ]
    if len(cqe_sequences) != len(set(cqe_sequences)):
        raise ValueError(f"{path}.wqes: duplicate CQE sequence")
    if completions is None:
        return
    ordered = sorted(completions, key=lambda row: (row.flow_id, row.wqe_id or 0))
    if list(completions) != ordered:
        raise ValueError(f"{path}.completion_rows: rows are not sorted by flow ID")
    if len(completions) != len(wqes):
        raise ValueError(f"{path}: completion and WQE projections are not one to one")
    by_id = {wqe.wqe_id: wqe for wqe in wqes}
    seen: set[int] = set()
    for index, row in enumerate(completions):
        row_path = f"{path}.completion_rows[{index}]"
        if row.wqe_id is None or row.wqe_id in seen or row.wqe_id not in by_id:
            raise ValueError(f"{row_path}.wqe_id: unknown or duplicate WQE")
        seen.add(row.wqe_id)
        wqe = by_id[row.wqe_id]
        expected = (
            policy,
            wqe.flow_id,
            wqe.source,
            wqe.destination,
            wqe.flow_tag,
            wqe.payload_bytes,
            wqe.timeline.posted_at_ps,
            wqe.timeline.network_outcome_at_ps,
            wqe.key.wq_id,
            wqe.cq_id,
            wqe.key.post_sequence,
            wqe.cqe_sequence,
            wqe.cq_consume_sequence,
            wqe.transport_kind,
            wqe.transport_object_id,
        )
        actual = (
            row.profile,
            row.flow_id,
            row.source,
            row.destination,
            row.tag,
            row.payload_bytes,
            row.start_time_ps,
            row.completion_time_ps,
            row.sq_id,
            row.cq_id,
            row.sq_post_sequence,
            row.cq_post_sequence,
            row.cq_consume_sequence,
            row.transport_kind,
            row.transport_object_id,
        )
        if actual != expected or row.sq_dispatch_sequence != row.sq_post_sequence:
            raise ValueError(f"{row_path}: completion row disagrees with WQE projection")
        if mode is RnicHardwareMode.STRUCTURAL and row.rq_id is not None:
            raise ValueError(f"{row_path}.rq_id: structural send cannot own a receive WQ")


def rnic_session_result_from_json(value: Any) -> RnicSessionResultRecord:
    """Parse and reconcile one strict RNIC session result record."""

    path = "rnic_session_result"
    obj = _object(value, path)
    _fields(
        obj,
        path,
        required={
            "authority",
            "authority_counters",
            "completion_rows",
            "hardware_config_sha256",
            "hardware_mode",
            "quiescent",
            "schema",
            "session_id",
            "transport_policy",
            "wqes",
        },
    )
    schema = _string(obj["schema"], f"{path}.schema")
    if schema != RNIC_SESSION_RESULT_SCHEMA:
        raise ValueError(
            f"{path}.schema: expected {RNIC_SESSION_RESULT_SCHEMA!r}, got {schema!r}"
        )
    session_id, mode, authority, policy, digest = _config_identity(obj, path)
    counters = _authority_counters(obj["authority_counters"], f"{path}.authority_counters")
    wqes = tuple(
        _wqe(item, f"{path}.wqes[{index}]")
        for index, item in enumerate(_array(obj["wqes"], f"{path}.wqes"))
    )
    completions = tuple(
        _completion(item, f"{path}.completion_rows[{index}]")
        for index, item in enumerate(
            _array(obj["completion_rows"], f"{path}.completion_rows")
        )
    )
    if mode is RnicHardwareMode.STRUCTURAL:
        expected = (1, 0, len(wqes), 0)
    else:
        expected = (0, 1, 0, len(wqes) * 2)
    actual = (
        counters.native_session_constructed,
        counters.legacy_ledger_constructed,
        counters.native_posts,
        counters.legacy_mutations,
    )
    if actual != expected:
        raise ValueError(f"{path}.authority_counters: mode-exclusivity mismatch")
    _validate_projection_set(
        path=path,
        session_id=session_id,
        mode=mode,
        policy=policy,
        wqes=wqes,
        completions=completions,
    )
    return RnicSessionResultRecord(
        session_id,
        mode,
        authority,
        policy,
        digest,
        counters,
        _boolean(obj["quiescent"], f"{path}.quiescent"),
        wqes,
        completions,
    )


def _timeline_v2(value: Any, path: str, *, wq_kind: str) -> RnicWqeTimeline:
    obj = _object(value, path)
    _fields(obj, path, required=_WQE_TIMELINE_V2_FIELDS)
    values = {
        name: _optional_integer(obj[name], f"{path}.{name}", nonnegative=True)
        for name in _WQE_TIMELINE_V2_FIELDS - {"posted_at_ps"}
    }
    values["posted_at_ps"] = _integer(
        obj["posted_at_ps"], f"{path}.posted_at_ps", nonnegative=True
    )
    timeline = RnicWqeTimeline(**values)
    if (
        timeline.ibverbs_entry_at_ps is not None
        and timeline.ibverbs_entry_at_ps > timeline.posted_at_ps
    ):
        raise ValueError(f"{path}: ibverbs_entry_at_ps cannot postdate posted_at_ps")
    ordered = (
        timeline.doorbelled_at_ps,
        timeline.doorbell_seen_at_ps,
        timeline.wqe_fetch_begin_at_ps,
        timeline.wqe_fetch_end_at_ps,
        timeline.qpc_ready_at_ps,
        timeline.admitted_at_ps,
        timeline.network_accepted_at_ps,
        timeline.first_packet_at_ps,
        timeline.last_packet_at_ps,
        timeline.network_outcome_at_ps,
        timeline.matched_at_ps,
        timeline.transport_retired_at_ps,
        timeline.cqe_visible_at_ps,
        timeline.polled_at_ps,
        timeline.reclaimed_at_ps,
        timeline.sq_reclaimed_at_ps,
    )
    previous = timeline.posted_at_ps
    for timestamp in ordered:
        if timestamp is None:
            continue
        if timestamp < previous:
            raise ValueError(f"{path}: timestamps must be monotonic")
        previous = timestamp
    if (timeline.first_packet_at_ps is None) != (timeline.last_packet_at_ps is None):
        raise ValueError(f"{path}: first and last packet timestamps must appear together")
    if timeline.first_packet_at_ps is not None and timeline.network_accepted_at_ps is None:
        raise ValueError(f"{path}: packet timestamps require network acceptance")
    if timeline.first_packet_at_ps is None:
        if timeline.derived_start_latency_ps is not None:
            raise ValueError(
                f"{path}: derived_start_latency_ps requires first_packet_at_ps"
            )
    else:
        base = (
            timeline.ibverbs_entry_at_ps
            if timeline.ibverbs_entry_at_ps is not None
            else timeline.posted_at_ps
        )
        if timeline.derived_start_latency_ps != timeline.first_packet_at_ps - base:
            raise ValueError(
                f"{path}: derived_start_latency_ps disagrees with first_packet_at_ps"
            )
    if timeline.reclaimed_at_ps is None:
        raise ValueError(f"{path}: quiescent v2 WQE requires reclaimed_at_ps")
    if wq_kind == "send":
        if timeline.sq_reclaimed_at_ps != timeline.reclaimed_at_ps:
            raise ValueError(
                f"{path}: send WQE sq_reclaimed_at_ps must equal reclaimed_at_ps"
            )
    elif timeline.sq_reclaimed_at_ps is not None:
        raise ValueError(f"{path}: receive WQE cannot carry sq_reclaimed_at_ps")
    return timeline


def _wqe_v2(value: Any, path: str) -> RnicWqeProjectionRecord:
    obj = _object(value, path)
    names = {
        "completion_status",
        "cq_consume_sequence",
        "cq_id",
        "cq_producer_index",
        "cqe_sequence",
        "destination",
        "fence",
        "flow_id",
        "flow_tag",
        "inline_data",
        "key",
        "opcode",
        "payload_bytes",
        "qpn",
        "reclaimed_by_post_sequence",
        "signaled",
        "source",
        "sq_reclaim_reason",
        "state",
        "timeline",
        "transport_kind",
        "transport_object_id",
        "wqe_id",
        "wqebb_count",
        "wr_id",
    }
    _fields(obj, path, required=names)
    key = _wqe_key(obj["key"], f"{path}.key")
    completion_status = _choice(
        obj["completion_status"], _WQE_V2_STATUSES, f"{path}.completion_status"
    )
    reclaim_reason = _optional_string(
        obj["sq_reclaim_reason"], f"{path}.sq_reclaim_reason"
    )
    if reclaim_reason is not None:
        reclaim_reason = _choice(
            reclaim_reason, _WQE_V2_RECLAIM_REASONS, f"{path}.sq_reclaim_reason"
        )
    record = RnicWqeProjectionRecord(
        key=key,
        wqe_id=_integer(obj["wqe_id"], f"{path}.wqe_id", minimum=1),
        wr_id=_optional_integer(obj["wr_id"], f"{path}.wr_id", nonnegative=True),
        flow_id=_integer(obj["flow_id"], f"{path}.flow_id", nonnegative=True),
        flow_tag=_integer(obj["flow_tag"], f"{path}.flow_tag", nonnegative=True),
        source=_integer(obj["source"], f"{path}.source", nonnegative=True),
        destination=_integer(
            obj["destination"], f"{path}.destination", nonnegative=True
        ),
        payload_bytes=_integer(
            obj["payload_bytes"], f"{path}.payload_bytes", nonnegative=True
        ),
        qpn=_optional_integer(obj["qpn"], f"{path}.qpn", minimum=1),
        signaled=_boolean(obj["signaled"], f"{path}.signaled"),
        opcode=_choice(obj["opcode"], _WQE_V2_OPCODES, f"{path}.opcode"),
        timeline=_timeline_v2(
            obj["timeline"], f"{path}.timeline", wq_kind=key.wq_kind
        ),
        state=_choice(
            obj["state"],
            {
                "posted",
                "doorbelled",
                "awaiting_fence",
                "in_flight",
                "awaiting_ordered_retirement",
                "retired_unsignaled",
                "completion_pending",
                "cqe_visible",
                "reclaimed",
                "completed",
                "error",
            },
            f"{path}.state",
        ),
        completion_status=completion_status,
        cq_id=_integer(obj["cq_id"], f"{path}.cq_id", minimum=1),
        cqe_sequence=_optional_integer(
            obj["cqe_sequence"], f"{path}.cqe_sequence", minimum=1
        ),
        cq_producer_index=_optional_integer(
            obj["cq_producer_index"], f"{path}.cq_producer_index", nonnegative=True
        ),
        cq_consume_sequence=_optional_integer(
            obj["cq_consume_sequence"], f"{path}.cq_consume_sequence", minimum=1
        ),
        transport_kind=_string(obj["transport_kind"], f"{path}.transport_kind"),
        transport_object_id=_integer(
            obj["transport_object_id"], f"{path}.transport_object_id", nonnegative=True
        ),
        fence=_boolean(obj["fence"], f"{path}.fence"),
        inline_data=_boolean(obj["inline_data"], f"{path}.inline_data"),
        wqebb_count=_integer(obj["wqebb_count"], f"{path}.wqebb_count", minimum=1),
        sq_reclaim_reason=reclaim_reason,
        reclaimed_by_post_sequence=_optional_integer(
            obj["reclaimed_by_post_sequence"],
            f"{path}.reclaimed_by_post_sequence",
            minimum=1,
        ),
    )
    if record.key.session_id.strip() == "" or record.key.endpoint != record.source:
        raise ValueError(f"{path}.key: stable key disagrees with WQE fields")
    if (record.transport_kind == "none") != (record.transport_object_id == 0):
        raise ValueError(f"{path}: transport kind none must match object ID zero")
    if record.key.wq_kind == "send":
        if record.opcode == "recv":
            raise ValueError(f"{path}.opcode: send queue cannot carry recv opcode")
        if record.qpn is None:
            raise ValueError(f"{path}.qpn: send WQE requires a QPN")
        if record.sq_reclaim_reason is None:
            raise ValueError(f"{path}.sq_reclaim_reason: send WQE requires reclaim reason")
    else:
        if record.opcode != "recv" or not record.signaled:
            raise ValueError(
                f"{path}: receive WQE must be signaled with recv opcode"
            )
        if record.sq_reclaim_reason is not None or (
            record.reclaimed_by_post_sequence is not None
        ):
            raise ValueError(
                f"{path}: receive WQE cannot carry SQ reclaim provenance"
            )
        if record.key.wq_kind == "shared_receive":
            if record.qpn is not None or record.transport_kind != "none":
                raise ValueError(
                    f"{path}: SRQ receive WQE cannot pre-bind QPN or transport"
                )
        elif record.qpn is None:
            raise ValueError(f"{path}.qpn: RQ receive WQE requires a QPN")
    cqe_presence = {
        record.cqe_sequence is not None,
        record.cq_producer_index is not None,
        record.cq_consume_sequence is not None,
    }
    if len(cqe_presence) != 1:
        raise ValueError(f"{path}: CQ sequence fields must be present together")
    has_cqe = record.cqe_sequence is not None
    requires_cqe = record.signaled or record.completion_status != "success"
    if has_cqe != requires_cqe:
        raise ValueError(f"{path}: signaling and status must match CQ sequence presence")
    if (record.timeline.cqe_visible_at_ps is not None) != requires_cqe or (
        record.timeline.polled_at_ps is not None
    ) != requires_cqe:
        raise ValueError(f"{path}: signaling and status must match the CQ timeline")
    if has_cqe and record.cq_consume_sequence != (record.cq_producer_index or 0) + 1:
        raise ValueError(f"{path}: CQ producer index and consume sequence disagree")
    if (
        record.timeline.network_outcome_at_ps is None
        or record.timeline.transport_retired_at_ps is None
    ):
        raise ValueError(f"{path}: terminal WQE requires outcome and retirement")
    return record


def _rx_match_v2(value: Any, path: str) -> RnicRxMatchProjection:
    obj = _object(value, path)
    _fields(
        obj,
        path,
        required={
            "matched_at_ps",
            "matched_bytes",
            "matched_qpn",
            "receive_key",
            "send_key",
        },
    )
    return RnicRxMatchProjection(
        send_key=_wqe_key(obj["send_key"], f"{path}.send_key"),
        receive_key=_wqe_key(obj["receive_key"], f"{path}.receive_key"),
        matched_at_ps=_integer(
            obj["matched_at_ps"], f"{path}.matched_at_ps", nonnegative=True
        ),
        matched_qpn=_integer(obj["matched_qpn"], f"{path}.matched_qpn", minimum=1),
        matched_bytes=_integer(
            obj["matched_bytes"], f"{path}.matched_bytes", nonnegative=True
        ),
    )


def _rnic_bookkeeping_v2_from_obj(
    obj: Mapping[str, Any], path: str
) -> RnicBookkeepingProjection:
    _fields(
        obj,
        path,
        required={
            "authority",
            "hardware_config_sha256",
            "hardware_mode",
            "rx_matches",
            "schema",
            "session_id",
            "wqes",
        },
    )
    shim = dict(obj)
    shim["transport_policy"] = "bookkeeping-projection-v2"
    session_id, mode, authority, _, digest = _config_identity(shim, path)
    if mode is not RnicHardwareMode.STRUCTURAL:
        raise ValueError(f"{path}.hardware_mode: v2 bookkeeping requires structural mode")
    wqes = tuple(
        _wqe_v2(item, f"{path}.wqes[{index}]")
        for index, item in enumerate(_array(obj["wqes"], f"{path}.wqes"))
    )
    rx_matches = tuple(
        _rx_match_v2(item, f"{path}.rx_matches[{index}]")
        for index, item in enumerate(_array(obj["rx_matches"], f"{path}.rx_matches"))
    )
    keys = [wqe.key for wqe in wqes]
    ids = [wqe.wqe_id for wqe in wqes]
    if len(keys) != len(set(keys)) or len(ids) != len(set(ids)):
        raise ValueError(f"{path}.wqes: duplicate stable key or WQE ID")
    if any(wqe.key.session_id != session_id for wqe in wqes):
        raise ValueError(f"{path}.wqes: key does not belong to the session")
    if any(
        (
            (wqe.signaled or wqe.completion_status != "success")
            and wqe.state != "completed"
        )
        or (
            not wqe.signaled
            and wqe.completion_status == "success"
            and wqe.state != "reclaimed"
        )
        for wqe in wqes
    ):
        raise ValueError(f"{path}.wqes: result contains a nonterminal WQE state")
    cqe_sequences = [
        (wqe.key.endpoint, wqe.cq_id, wqe.cqe_sequence)
        for wqe in wqes
        if wqe.cqe_sequence is not None
    ]
    if len(cqe_sequences) != len(set(cqe_sequences)):
        raise ValueError(f"{path}.wqes: duplicate CQE sequence")
    by_key = {wqe.key: wqe for wqe in wqes}
    seen_sends: set[RnicWqeProjectionKey] = set()
    seen_recvs: set[RnicWqeProjectionKey] = set()
    for idx, match in enumerate(rx_matches):
        mpath = f"{path}.rx_matches[{idx}]"
        if match.send_key not in by_key or match.receive_key not in by_key:
            raise ValueError(f"{mpath}: RX match references unknown WQE key")
        if match.send_key in seen_sends or match.receive_key in seen_recvs:
            raise ValueError(f"{mpath}: duplicate RX match participation")
        seen_sends.add(match.send_key)
        seen_recvs.add(match.receive_key)
        send_wqe = by_key[match.send_key]
        recv_wqe = by_key[match.receive_key]
        if (
            send_wqe.key.wq_kind != "send"
            or send_wqe.opcode in _WQE_V2_ONE_SIDED_OPCODES
        ):
            raise ValueError(f"{mpath}.send_key: invalid two-sided send WQE")
        if recv_wqe.key.wq_kind not in {"receive", "shared_receive"}:
            raise ValueError(f"{mpath}.receive_key: invalid receive WQE")
        if (
            match.matched_bytes != send_wqe.payload_bytes
            or recv_wqe.payload_bytes < match.matched_bytes
        ):
            raise ValueError(f"{mpath}.matched_bytes: payload length mismatch")
        if (
            send_wqe.timeline.matched_at_ps != match.matched_at_ps
            or recv_wqe.timeline.matched_at_ps != match.matched_at_ps
        ):
            raise ValueError(f"{mpath}.matched_at_ps: timeline match mismatch")
    return RnicBookkeepingProjection(
        session_id=session_id,
        hardware_mode=mode,
        authority=authority,
        hardware_config_sha256=digest,
        wqes=wqes,
        rx_matches=rx_matches,
        schema=RNIC_BOOKKEEPING_V2_SCHEMA,
    )


def rnic_bookkeeping_projection_from_json(value: Any) -> RnicBookkeepingProjection:
    """Parse the read-only WQE bookkeeping projection of a session result."""

    path = "rnic_bookkeeping"
    obj = _object(value, path)
    if "schema" in obj and obj["schema"] == RNIC_BOOKKEEPING_V2_SCHEMA:
        return _rnic_bookkeeping_v2_from_obj(obj, path)
    _fields(
        obj,
        path,
        required={
            "authority",
            "hardware_config_sha256",
            "hardware_mode",
            "schema",
            "session_id",
            "wqes",
        },
    )
    schema = _string(obj["schema"], f"{path}.schema")
    if schema != RNIC_BOOKKEEPING_SCHEMA:
        raise ValueError(
            f"{path}.schema: expected {RNIC_BOOKKEEPING_SCHEMA!r}, got {schema!r}"
        )
    shim = dict(obj)
    shim["transport_policy"] = "bookkeeping-projection"
    session_id, mode, authority, _, digest = _config_identity(shim, path)
    wqes = tuple(
        _wqe(item, f"{path}.wqes[{index}]")
        for index, item in enumerate(_array(obj["wqes"], f"{path}.wqes"))
    )
    _validate_projection_set(
        path=path,
        session_id=session_id,
        mode=mode,
        policy="bookkeeping-projection",
        wqes=wqes,
        completions=None,
    )
    return RnicBookkeepingProjection(session_id, mode, authority, digest, wqes)


def canonical_bypass_parameters(
    parameters: Mapping[str, str | int | bool],
) -> tuple[tuple[str, str], ...]:
    """Canonicalize path-free semantic knobs from a structured run config.

    Executable, GOAL, topology and output paths are deliberately not accepted.
    Profile and seed have their own explicit identity fields.
    """

    if not isinstance(parameters, Mapping) or not parameters:
        raise TypeError("parameters: expected a nonempty mapping")
    result: list[tuple[str, str]] = []
    for name, value in parameters.items():
        if type(name) is not str or _BYPASS_PARAMETER_RE.fullmatch(name) is None:
            raise ValueError(
                "parameters: names must be lowercase semantic identifiers"
            )
        if name in _BYPASS_PARAMETER_EXCLUSIONS or name.endswith(
            (
                "_argv",
                "_binary",
                "_command",
                "_dir",
                "_executable",
                "_file",
                "_output",
                "_path",
            )
        ):
            raise ValueError(f"parameters.{name}: diagnostic identity is excluded")
        if type(value) is bool:
            rendered = "true" if value else "false"
        elif type(value) is int and value >= 0:
            rendered = str(value)
        elif (
            type(value) is str
            and value
            and "\x00" not in value
            and "/" not in value
            and "\\" not in value
            and not value.startswith(("-", ".", "~"))
            and not value.endswith(
                (".bin", ".csv", ".goal", ".json", ".txt")
            )
        ):
            rendered = value
        else:
            raise TypeError(
                f"parameters.{name}: expected a nonnegative int, bool or nonempty string"
            )
        result.append((name, rendered))
    result.sort()
    return tuple(result)


def read_bypass_artifacts(paths: BypassArtifactPaths) -> BypassArtifacts:
    """Load one immutable bypass comparison bundle from explicit paths."""

    if not isinstance(paths, BypassArtifactPaths):
        raise TypeError("paths: expected BypassArtifactPaths")
    artifacts = BypassArtifacts(
        goal_text=paths.goal_text.read_bytes(),
        goal_binary=paths.goal_binary.read_bytes(),
        topology=paths.topology.read_bytes(),
        profile=paths.profile,
        seed=paths.seed,
        baseline_parameters=paths.baseline_parameters,
        completion_csv=paths.completion_csv.read_bytes(),
        canonical_completion=paths.canonical_completion.read_bytes(),
        step_results=paths.step_results.read_bytes(),
        replay_summary=paths.replay_summary.read_bytes(),
    )
    _validate_artifacts(artifacts, "paths")
    return artifacts


def _validate_artifacts(value: BypassArtifacts, path: str) -> None:
    if not isinstance(value, BypassArtifacts):
        raise TypeError(f"{path}: expected BypassArtifacts")
    for name in (
        "goal_text",
        "goal_binary",
        "topology",
        "completion_csv",
        "canonical_completion",
        "step_results",
        "replay_summary",
    ):
        payload = getattr(value, name)
        if type(payload) is not bytes:
            raise TypeError(f"{path}.{name}: expected bytes")
    if not isinstance(value.profile, str) or not value.profile.strip():
        raise TypeError(f"{path}.profile: expected a nonblank string")
    if type(value.seed) is not int or value.seed < 0:
        raise TypeError(f"{path}.seed: expected a nonnegative integer")
    parameters = value.baseline_parameters
    if (
        not isinstance(parameters, tuple)
        or not parameters
        or any(
            not isinstance(item, tuple)
            or len(item) != 2
            or type(item[0]) is not str
            or type(item[1]) is not str
            for item in parameters
        )
    ):
        raise TypeError(
            f"{path}.baseline_parameters: expected canonical string pairs"
        )
    names = [name for name, _ in parameters]
    if len(names) != len(set(names)):
        raise ValueError(f"{path}.baseline_parameters: duplicate semantic key")
    canonical = canonical_bypass_parameters(dict(parameters))
    if parameters != canonical:
        raise ValueError(
            f"{path}.baseline_parameters: pairs are not canonical and sorted"
        )


def compare_bypass_artifacts(
    reference: BypassArtifacts, candidate: BypassArtifacts
) -> BypassArtifactComparison:
    """Compare exactly the frozen bypass inputs and behavioral artifacts."""

    _validate_artifacts(reference, "reference")
    _validate_artifacts(candidate, "candidate")
    return BypassArtifactComparison(
        input_matches=tuple(
            (name, getattr(reference, name) == getattr(candidate, name))
            for name in (
                "goal_text",
                "goal_binary",
                "topology",
                "profile",
                "seed",
                "baseline_parameters",
            )
        ),
        behavioral_matches=tuple(
            (name, getattr(reference, name) == getattr(candidate, name))
            for name in (
                "completion_csv",
                "canonical_completion",
                "step_results",
                "replay_summary",
            )
        ),
    )


def assert_bypass_artifact_identity(
    reference: BypassArtifacts, candidate: BypassArtifacts
) -> BypassArtifactComparison:
    """Return an exact comparison or raise with the changed byte classes."""

    comparison = compare_bypass_artifacts(reference, candidate)
    if not comparison.equivalent:
        raise ValueError(
            "bypass artifact identity failed: "
            f"changed_inputs={list(comparison.changed_inputs)}, "
            f"changed_artifacts={list(comparison.changed_artifacts)}"
        )
    return comparison


def _completion_csv_rows(payload: str) -> tuple[tuple[str, ...], ...]:
    reader = csv.reader(io.StringIO(payload, newline=""))
    return tuple(tuple(row) for row in reader)


def _render_completion_csv(rows: Sequence[RnicCompletionProjection]) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(_COMPLETION_CSV_HEADER)
    for row in rows:
        writer.writerow(
            (
                row.profile,
                row.flow_id,
                row.source,
                row.destination,
                row.tag,
                row.payload_bytes,
                row.start_time_ps,
                row.completion_time_ps,
                row.fct_ps,
                row.wqe_id,
                row.sq_id,
                row.rq_id,
                row.cq_id,
                row.sq_post_sequence,
                row.sq_dispatch_sequence,
                row.cq_post_sequence,
                row.cq_consume_sequence,
                row.transport_kind,
                row.transport_object_id,
            )
        )
    return output.getvalue()


def _true_guard_map(
    value: Any, path: str, expected_names: frozenset[str]
) -> dict[str, bool]:
    obj = _object(value, path)
    _fields(obj, path, required=set(expected_names))
    result = {name: _boolean(obj[name], f"{path}.{name}") for name in sorted(obj)}
    if not all(result.values()):
        failed = [name for name, passed in result.items() if not passed]
        raise AssertionError(f"{path}: failed guards {failed}")
    return result


def validate_session_record_study(
    native: Mapping[str, Any],
    *,
    policies: Sequence[str],
    sq_depths: Sequence[int],
    doorbell_services_ps: Sequence[int],
    artifact_names: Sequence[str],
) -> dict[str, Any]:
    """Validate the frozen component-study report emitted by the native test."""

    report = _object(native, "study")
    _fields(
        report,
        "study",
        required={
            "authority_negative_controls",
            "bypass_bookkeeping",
            "bypass_config",
            "bypass_result",
            "dma_config",
            "hash_rows",
            "inactive_hash_guards",
            "projection_checks",
            "schema",
            "sensitivity_rows",
            "structural_bookkeeping",
            "structural_completion_csv",
            "structural_config",
            "structural_result",
        },
    )
    if report["schema"] != "simllm-rnic-session-record-study-v1":
        raise ValueError("study.schema: unexpected native study schema")

    expected_cells = {
        (sq_depth, doorbell, policy)
        for sq_depth in sq_depths
        for doorbell in doorbell_services_ps
        for policy in policies
    }
    hashes: dict[tuple[int, int, str], str] = {}
    for index, item in enumerate(_array(report["hash_rows"], "study.hash_rows")):
        path = f"study.hash_rows[{index}]"
        row = _object(item, path)
        _fields(
            row,
            path,
            required={"config", "doorbell_service_ps", "policy", "sq_depth"},
        )
        config = rnic_session_config_from_json(row["config"])
        key = (
            _integer(row["sq_depth"], f"{path}.sq_depth", minimum=1),
            _integer(
                row["doorbell_service_ps"],
                f"{path}.doorbell_service_ps",
                nonnegative=True,
            ),
            _string(row["policy"], f"{path}.policy"),
        )
        if config.transport_policy != key[2] or config.hardware_config_sha256 is None:
            raise ValueError(f"{path}.config: row identity mismatch")
        if key in hashes:
            raise ValueError(f"{path}: duplicate hash cell")
        hashes[key] = config.hardware_config_sha256
    if set(hashes) != expected_cells:
        raise ValueError("study.hash_rows: frozen 2 by 2 by 3 grid mismatch")

    policy_pair_checks = 0
    cell_hashes: dict[tuple[int, int], str] = {}
    for sq_depth in sq_depths:
        for doorbell in doorbell_services_ps:
            values = [hashes[(sq_depth, doorbell, policy)] for policy in policies]
            policy_pair_checks += len(values) * (len(values) - 1) // 2
            if len(set(values)) != 1:
                raise AssertionError("transport policy changed the hardware hash")
            cell_hashes[(sq_depth, doorbell)] = values[0]
    if len(set(cell_hashes.values())) != len(cell_hashes):
        raise AssertionError("distinct hardware cells collided")
    adjacent_changes = []
    for sq_depth in sq_depths:
        for first, second in itertools.pairwise(doorbell_services_ps):
            adjacent_changes.append(
                cell_hashes[(sq_depth, first)] != cell_hashes[(sq_depth, second)]
            )
    for doorbell in doorbell_services_ps:
        for first, second in itertools.pairwise(sq_depths):
            adjacent_changes.append(
                cell_hashes[(first, doorbell)] != cell_hashes[(second, doorbell)]
            )
    if not all(adjacent_changes):
        raise AssertionError("an adjacent hardware-axis mutation did not change the hash")

    sensitivity_rows: list[dict[str, str]] = []
    observed_sensitivity: dict[str, set[str]] = {
        group: set() for group in _EXPECTED_SENSITIVITY_BY_GROUP
    }
    for index, item in enumerate(
        _array(report["sensitivity_rows"], "study.sensitivity_rows")
    ):
        path = f"study.sensitivity_rows[{index}]"
        row = _object(item, path)
        _fields(row, path, required={"after_hash", "before_hash", "field", "group"})
        field = _string(row["field"], f"{path}.field")
        group = _string(row["group"], f"{path}.group")
        before = _sha256(row["before_hash"], f"{path}.before_hash")
        after = _sha256(row["after_hash"], f"{path}.after_hash")
        if before == after:
            raise AssertionError(f"effective hardware mutation did not change hash: {field}")
        if group not in observed_sensitivity:
            raise AssertionError(f"unexpected effective-field sensitivity group: {group}")
        if field in observed_sensitivity[group]:
            raise AssertionError(f"duplicate effective-field sensitivity label: {field}")
        observed_sensitivity[group].add(field)
        sensitivity_rows.append(
            {
                "after_hash": after,
                "before_hash": before,
                "field": field,
                "group": group,
            }
        )
    expected_sensitivity = {
        group: set(fields) for group, fields in _EXPECTED_SENSITIVITY_BY_GROUP.items()
    }
    if observed_sensitivity != expected_sensitivity:
        missing = {
            group: sorted(expected_sensitivity[group] - observed_sensitivity[group])
            for group in expected_sensitivity
            if expected_sensitivity[group] - observed_sensitivity[group]
        }
        extra = {
            group: sorted(observed_sensitivity[group] - expected_sensitivity[group])
            for group in expected_sensitivity
            if observed_sensitivity[group] - expected_sensitivity[group]
        }
        raise AssertionError(
            f"effective-field sensitivity census mismatch: missing={missing}, extra={extra}"
        )

    guards = _true_guard_map(
        report["inactive_hash_guards"],
        "study.inactive_hash_guards",
        _EXPECTED_INACTIVE_HASH_GUARDS,
    )

    dma_config = rnic_session_config_from_json(report["dma_config"])
    if (
        dma_config.effective_hardware is None
        or not dma_config.effective_hardware["dma"]["enabled"]
    ):
        raise AssertionError("DMA reader fixture did not retain enabled hardware")
    structural_config = rnic_session_config_from_json(report["structural_config"])
    bypass_config = rnic_session_config_from_json(report["bypass_config"])
    structural_result = rnic_session_result_from_json(report["structural_result"])
    bypass_result = rnic_session_result_from_json(report["bypass_result"])
    structural_bookkeeping = rnic_bookkeeping_projection_from_json(
        report["structural_bookkeeping"]
    )
    bypass_bookkeeping = rnic_bookkeeping_projection_from_json(
        report["bypass_bookkeeping"]
    )
    structural_identity = (
        structural_config.session_id,
        structural_config.hardware_mode,
        structural_config.authority,
        structural_config.transport_policy,
        structural_config.hardware_config_sha256,
    )
    bypass_identity = (
        bypass_config.session_id,
        bypass_config.hardware_mode,
        bypass_config.authority,
        bypass_config.transport_policy,
        bypass_config.hardware_config_sha256,
    )
    if structural_identity != (
        structural_result.session_id,
        structural_result.hardware_mode,
        structural_result.authority,
        structural_result.transport_policy,
        structural_result.hardware_config_sha256,
    ):
        raise AssertionError("structural config/result identity mismatch")
    if bypass_identity != (
        bypass_result.session_id,
        bypass_result.hardware_mode,
        bypass_result.authority,
        bypass_result.transport_policy,
        bypass_result.hardware_config_sha256,
    ):
        raise AssertionError("bypass config/result identity mismatch")
    if (
        structural_bookkeeping.session_id,
        structural_bookkeeping.hardware_mode,
        structural_bookkeeping.authority,
        structural_bookkeeping.hardware_config_sha256,
        structural_bookkeeping.wqes,
    ) != (
        structural_result.session_id,
        structural_result.hardware_mode,
        structural_result.authority,
        structural_result.hardware_config_sha256,
        structural_result.wqes,
    ):
        raise AssertionError("structural bookkeeping projection drifted")
    if (
        bypass_bookkeeping.session_id,
        bypass_bookkeeping.hardware_mode,
        bypass_bookkeeping.authority,
        bypass_bookkeeping.hardware_config_sha256,
        bypass_bookkeeping.wqes,
    ) != (
        bypass_result.session_id,
        bypass_result.hardware_mode,
        bypass_result.authority,
        bypass_result.hardware_config_sha256,
        bypass_result.wqes,
    ):
        raise AssertionError("bypass bookkeeping projection drifted")
    if bypass_config.hardware_mode is not RnicHardwareMode.BYPASS:
        raise AssertionError("bypass config is not explicitly labeled")
    if not structural_result.quiescent or not bypass_result.quiescent:
        raise AssertionError("study result records must be quiescent")
    structural_counters = structural_result.authority_counters
    bypass_counters = bypass_result.authority_counters
    if len(structural_result.wqes) != 2 or (
        structural_counters.native_session_constructed,
        structural_counters.legacy_ledger_constructed,
        structural_counters.native_posts,
        structural_counters.legacy_mutations,
    ) != (1, 0, 2, 0):
        raise AssertionError(
            "structural study fixture must retain two WQEs and counters (1, 0, 2, 0)"
        )
    if len(bypass_result.wqes) != 2 or (
        bypass_counters.native_session_constructed,
        bypass_counters.legacy_ledger_constructed,
        bypass_counters.native_posts,
        bypass_counters.legacy_mutations,
    ) != (0, 1, 0, 4):
        raise AssertionError(
            "bypass study fixture must retain two WQEs and counters (0, 1, 0, 4)"
        )

    projection_checks = _true_guard_map(
        report["projection_checks"],
        "study.projection_checks",
        _EXPECTED_PROJECTION_CHECKS,
    )
    negative = _true_guard_map(
        report["authority_negative_controls"],
        "study.authority_negative_controls",
        _EXPECTED_AUTHORITY_NEGATIVE_CONTROLS,
    )

    completion_csv = _string(
        report["structural_completion_csv"], "study.structural_completion_csv"
    )
    if "\r" in completion_csv or completion_csv != _render_completion_csv(
        structural_result.completion_rows
    ):
        raise AssertionError("completion CSV bytes disagree with the result projection")
    csv_rows = _completion_csv_rows(completion_csv)
    if len(csv_rows) != len(structural_result.completion_rows) + 1:
        raise AssertionError("completion CSV row count disagrees with result")

    reference = BypassArtifacts(
        goal_text=b"num_ranks 2\nrank 0 { send 4096b to 1 tag 7 }\n",
        goal_binary=b"\x00GOAL\x01fixture",
        topology=b"nodes 2\nlinks 0 1 400G\n",
        profile="rnic-nn-fluid",
        seed=7,
        baseline_parameters=canonical_bypass_parameters(
            {"linkspeed_bps": 400_000_000_000}
        ),
        completion_csv=b"profile,flow_id\nrnic-nn-fluid,1\n",
        canonical_completion=b'[{"flow_id":1,"jct_ps":80}]\n',
        step_results=b'[[0,0,80,"rnic-nn-fluid"]]\n',
        replay_summary=b'{"tpot_ps":80,"ttft_ps":80}\n',
    )
    identical = compare_bypass_artifacts(reference, reference)
    if not identical.equivalent:
        raise AssertionError("equal bypass bundle did not compare equal")
    expected_artifacts = {
        "completion_csv",
        "canonical_completion",
        "step_results",
        "replay_summary",
    }
    if set(artifact_names) != expected_artifacts or len(artifact_names) != len(
        expected_artifacts
    ):
        raise AssertionError("bypass artifact inventory drifted")
    mutation_rejections = 0
    for name in artifact_names:
        values = {
            field: getattr(reference, field)
            for field in reference.__dataclass_fields__
        }
        values[name] += b"!"
        comparison = compare_bypass_artifacts(reference, BypassArtifacts(**values))
        if comparison.changed_artifacts != (name,) or comparison.changed_inputs:
            raise AssertionError(f"bypass checker misclassified mutation {name}")
        mutation_rejections += 1
    input_mutation_rejections = 0
    input_names = (
        "goal_text",
        "goal_binary",
        "topology",
        "profile",
        "seed",
        "baseline_parameters",
    )
    for name in input_names:
        values = {
            field: getattr(reference, field)
            for field in reference.__dataclass_fields__
        }
        original = values[name]
        if type(original) is bytes:
            values[name] = original + b"!"
        elif type(original) is str:
            values[name] = original + "-changed"
        elif type(original) is int:
            values[name] = original + 1
        elif name == "baseline_parameters":
            changed_parameters = dict(original)
            first_parameter = min(changed_parameters)
            changed_parameters[first_parameter] += "-changed"
            values[name] = canonical_bypass_parameters(changed_parameters)
        else:
            raise AssertionError(f"unsupported bypass input guard: {name}")
        comparison = compare_bypass_artifacts(reference, BypassArtifacts(**values))
        if comparison.changed_inputs != (name,) or comparison.changed_artifacts:
            raise AssertionError(f"bypass checker misclassified input mutation {name}")
        input_mutation_rejections += 1

    return {
        "schema": "simllm-rnic-session-record-study-results-v1",
        "policy_invariance": {
            "hardware_cells": len(cell_hashes),
            "pair_checks_passed": policy_pair_checks,
            "pair_checks_total": policy_pair_checks,
            "unique_cell_hashes": len(set(cell_hashes.values())),
        },
        "hardware_hashes": [
            {
                "doorbell_service_ps": doorbell,
                "hardware_config_sha256": cell_hashes[(sq_depth, doorbell)],
                "sq_depth": sq_depth,
            }
            for sq_depth in sq_depths
            for doorbell in doorbell_services_ps
        ],
        "policy_hash_rows": [
            {
                "doorbell_service_ps": doorbell,
                "hardware_config_sha256": hashes[(sq_depth, doorbell, policy)],
                "policy": policy,
                "sq_depth": sq_depth,
            }
            for sq_depth in sq_depths
            for doorbell in doorbell_services_ps
            for policy in policies
        ],
        "active_sensitivity": {
            "adjacent_axis_changes_passed": sum(adjacent_changes),
            "adjacent_axis_changes_total": len(adjacent_changes),
            "census_passed": len(sensitivity_rows),
            "census_total": len(sensitivity_rows),
            "groups": sorted(observed_sensitivity),
        },
        "sensitivity_rows": sensitivity_rows,
        "bypass_identity": {
            "equal_artifacts_passed": len(artifact_names),
            "equal_artifacts_total": len(artifact_names),
            "mutation_rejections_passed": mutation_rejections,
            "mutation_rejections_total": len(artifact_names),
            "input_mutation_rejections_passed": input_mutation_rejections,
            "input_mutation_rejections_total": len(input_names),
        },
        "authority_counters": {
            "structural": [
                structural_result.authority_counters.native_session_constructed,
                structural_result.authority_counters.legacy_ledger_constructed,
                structural_result.authority_counters.native_posts,
                structural_result.authority_counters.legacy_mutations,
            ],
            "bypass": [
                bypass_result.authority_counters.native_session_constructed,
                bypass_result.authority_counters.legacy_ledger_constructed,
                bypass_result.authority_counters.native_posts,
                bypass_result.authority_counters.legacy_mutations,
            ],
        },
        "fatal_guards": {
            "authority_negative_controls": negative,
            "inactive_hash_guards": guards,
            "projection_checks": projection_checks,
        },
        "reader_projection": {
            "bypass_mode": bypass_result.hardware_mode.value,
            "bypass_wqes": len(bypass_result.wqes),
            "completion_csv_sha256": hashlib.sha256(
                completion_csv.encode("utf-8")
            ).hexdigest(),
            "dma_config_sha256": dma_config.hardware_config_sha256,
            "structural_mode": structural_result.hardware_mode.value,
            "structural_wqes": len(structural_result.wqes),
        },
        "projection_wqes": len(structural_result.wqes),
    }


def project_rnic_bookkeeping_to_ledger(
    projection: RnicBookkeepingProjection | RnicSessionResultRecord,
    *,
    scope: Any = None,
) -> Any:
    """Project a native structural RNIC session projection into BookkeepingLedger v3."""

    from simllm.core.bookkeeping import (
        BookkeepingFact,
        BookkeepingScope,
        CreatedObjectKind,
        CreatedObjectRecord,
        CreatedObjectRef,
        ObjectOwner,
        RequestBookkeeper,
        SqReclaimReason,
        StructuralCompletionStatus,
        StructuralRxMatchRecord,
        StructuralWqeAliases,
        StructuralWqeEventKind,
        StructuralWqeKey,
        StructuralWqeLifecycleRecord,
        StructuralWqeOpcode,
        StructuralWqeRecord,
        StructuralWqKind,
    )

    if not isinstance(
        projection, (RnicBookkeepingProjection, RnicSessionResultRecord)
    ):
        raise TypeError(
            "projection must be an RnicBookkeepingProjection or RnicSessionResultRecord"
        )
    if (
        projection.hardware_mode is not RnicHardwareMode.STRUCTURAL
        or projection.authority is not RnicWqeAuthority.NATIVE
    ):
        raise ValueError(
            "structural WQE ledger projection requires native structural RNIC authority"
        )
    resolved_scope = scope if scope is not None else BookkeepingScope()
    if not isinstance(resolved_scope, BookkeepingScope):
        raise TypeError("scope must be a BookkeepingScope")

    bookkeeper = RequestBookkeeper()
    if not projection.wqes:
        return bookkeeper.snapshot()

    min_posted_ps = min(wqe.timeline.posted_at_ps for wqe in projection.wqes)
    esc_session = projection.session_id.replace("%", "%25").replace(":", "%3A")

    queue_kind_map = {
        "send": (StructuralWqKind.SEND, CreatedObjectKind.SEND_QUEUE),
        "receive": (StructuralWqKind.RECEIVE, CreatedObjectKind.RECEIVE_QUEUE),
        "shared_receive": (
            StructuralWqKind.SHARED_RECEIVE,
            CreatedObjectKind.SHARED_RECEIVE_QUEUE,
        ),
    }

    wq_refs: dict[tuple[int, str, int], CreatedObjectRef] = {}
    cq_refs: dict[tuple[int, int], CreatedObjectRef] = {}
    transport_refs: dict[tuple[int, str, int], CreatedObjectRef] = {}
    initial_objects: list[BookkeepingFact] = []

    for wqe in projection.wqes:
        wq_key = (wqe.key.endpoint, wqe.key.wq_kind, wqe.key.wq_id)
        if wq_key not in wq_refs:
            _, obj_kind = queue_kind_map[wqe.key.wq_kind]
            wq_ref = CreatedObjectRef(
                obj_kind,
                f"rnic-wq:{esc_session}:ep-{wqe.key.endpoint}:{wqe.key.wq_kind}:{wqe.key.wq_id}",
            )
            wq_refs[wq_key] = wq_ref
            initial_objects.append(
                CreatedObjectRecord(
                    ref=wq_ref,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    created_at_ps=min_posted_ps,
                    native_id=str(wqe.key.wq_id),
                    metadata=(
                        ("endpoint", wqe.key.endpoint),
                        ("session_id", projection.session_id),
                        ("wq_id", wqe.key.wq_id),
                        ("wq_kind", wqe.key.wq_kind),
                    ),
                )
            )
        cq_key = (wqe.key.endpoint, wqe.cq_id)
        if cq_key not in cq_refs:
            cq_ref = CreatedObjectRef(
                CreatedObjectKind.COMPLETION_QUEUE,
                f"rnic-cq:{esc_session}:ep-{wqe.key.endpoint}:{wqe.cq_id}",
            )
            cq_refs[cq_key] = cq_ref
            initial_objects.append(
                CreatedObjectRecord(
                    ref=cq_ref,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    created_at_ps=min_posted_ps,
                    native_id=str(wqe.cq_id),
                    metadata=(
                        ("cq_id", wqe.cq_id),
                        ("endpoint", wqe.key.endpoint),
                        ("session_id", projection.session_id),
                    ),
                )
            )
        if wqe.transport_kind != "none" and wqe.key.wq_kind != "shared_receive":
            tr_key = (wqe.key.endpoint, wqe.transport_kind, wqe.transport_object_id)
            if tr_key not in transport_refs:
                tr_obj_kind = (
                    CreatedObjectKind.RNIC_CN_LINK_PAIR
                    if "link" in wqe.transport_kind or "rnic-cn" in wqe.transport_kind
                    else CreatedObjectKind.DCQCN_QP
                )
                tr_ref = CreatedObjectRef(
                    tr_obj_kind,
                    f"rnic-transport:{esc_session}:ep-{wqe.key.endpoint}:"
                    f"{wqe.transport_kind}:{wqe.transport_object_id}",
                )
                transport_refs[tr_key] = tr_ref
                initial_objects.append(
                    CreatedObjectRecord(
                        ref=tr_ref,
                        owner=ObjectOwner.NETWORK_BACKEND,
                        created_at_ps=min_posted_ps,
                        native_id=str(wqe.transport_object_id),
                        parent_refs=(wq_refs[wq_key], cq_refs[cq_key]),
                        metadata=(
                            ("session_id", projection.session_id),
                            ("transport_kind", wqe.transport_kind),
                        ),
                    )
                )

    bookkeeper.extend(initial_objects)

    core_keys: list[StructuralWqeKey] = []
    wqe_records: list[tuple[int, int, StructuralWqeRecord]] = []
    for index, wqe in enumerate(projection.wqes):
        struct_wq_kind, _ = queue_kind_map[wqe.key.wq_kind]
        core_key = StructuralWqeKey(
            session_id=wqe.key.session_id,
            endpoint=wqe.key.endpoint,
            wq_kind=struct_wq_kind,
            wq_id=wqe.key.wq_id,
            post_sequence=wqe.key.post_sequence,
        )
        core_keys.append(core_key)
        tr_ref = (
            transport_refs[(wqe.key.endpoint, wqe.transport_kind, wqe.transport_object_id)]
            if wqe.transport_kind != "none" and wqe.key.wq_kind != "shared_receive"
            else None
        )
        record = StructuralWqeRecord(
            ref=CreatedObjectRef(
                CreatedObjectKind.NETWORK_WQE,
                f"rnic-wqe:{esc_session}:ep-{wqe.key.endpoint}:{wqe.key.wq_kind}:"
                f"{wqe.key.wq_id}:{wqe.key.post_sequence}",
            ),
            key=core_key,
            owner=ObjectOwner.NETWORK_BACKEND,
            posted_at_ps=wqe.timeline.posted_at_ps,
            opcode=StructuralWqeOpcode(wqe.opcode),
            signaled=wqe.signaled,
            payload_bytes=wqe.payload_bytes,
            work_queue_ref=wq_refs[(wqe.key.endpoint, wqe.key.wq_kind, wqe.key.wq_id)],
            completion_queue_ref=cq_refs[(wqe.key.endpoint, wqe.cq_id)],
            transport_ref=tr_ref,
            transport_kind=(
                wqe.transport_kind if tr_ref is not None else "none"
            ),
            destination_endpoint=(
                wqe.destination if struct_wq_kind is StructuralWqKind.SEND else None
            ),
            qpn=(
                wqe.qpn
                if struct_wq_kind is not StructuralWqKind.SHARED_RECEIVE
                else None
            ),
            aliases=StructuralWqeAliases(
                wr_id=wqe.wr_id,
                goal_flow_id=wqe.flow_id,
                native_wqe_id=wqe.wqe_id,
                backend_tokens=(f"flow_tag:{wqe.flow_tag}",),
            ),
            scope=resolved_scope,
            metadata=(("native_state", wqe.state),),
        )
        wqe_records.append((record.posted_at_ps, index, record))

    for _, _, record in sorted(wqe_records, key=lambda item: (item[0], item[1])):
        bookkeeper.append(record)

    polled_senders_by_sq: dict[tuple[str, int, int], list[tuple[int, int, StructuralWqeKey]]] = {}
    for wqe, core_key in zip(projection.wqes, core_keys):
        if (
            core_key.wq_kind is StructuralWqKind.SEND
            and wqe.timeline.polled_at_ps is not None
        ):
            sq_group = (core_key.session_id, core_key.endpoint, core_key.wq_id)
            polled_senders_by_sq.setdefault(sq_group, []).append(
                (core_key.post_sequence, wqe.timeline.polled_at_ps, core_key)
            )
    for group_list in polled_senders_by_sq.values():
        group_list.sort(key=lambda item: item[0])

    lifecycle_events: list[tuple[int, int, int, BookkeepingFact]] = []
    matched_bytes_by_recv_key: dict[StructuralWqeKey, int] = {}
    if isinstance(projection, RnicBookkeepingProjection):
        for match_index, rx_match in enumerate(projection.rx_matches):
            send_struct_kind, _ = queue_kind_map[rx_match.send_key.wq_kind]
            recv_struct_kind, _ = queue_kind_map[rx_match.receive_key.wq_kind]
            core_send_key = StructuralWqeKey(
                session_id=rx_match.send_key.session_id,
                endpoint=rx_match.send_key.endpoint,
                wq_kind=send_struct_kind,
                wq_id=rx_match.send_key.wq_id,
                post_sequence=rx_match.send_key.post_sequence,
            )
            core_recv_key = StructuralWqeKey(
                session_id=rx_match.receive_key.session_id,
                endpoint=rx_match.receive_key.endpoint,
                wq_kind=recv_struct_kind,
                wq_id=rx_match.receive_key.wq_id,
                post_sequence=rx_match.receive_key.post_sequence,
            )
            matched_bytes_by_recv_key[core_recv_key] = rx_match.matched_bytes
            lifecycle_events.append(
                (
                    rx_match.matched_at_ps,
                    -1,
                    match_index,
                    StructuralRxMatchRecord(
                        send_key=core_send_key,
                        receive_key=core_recv_key,
                        matched_at_ps=rx_match.matched_at_ps,
                        matched_qpn=rx_match.matched_qpn,
                        matched_bytes=rx_match.matched_bytes,
                    ),
                )
            )

    for index, (wqe, core_key) in enumerate(zip(projection.wqes, core_keys)):
        cq_ref = cq_refs[(wqe.key.endpoint, wqe.cq_id)]
        assert wqe.completion_status is not None
        status = StructuralCompletionStatus(wqe.completion_status)
        done_bytes = matched_bytes_by_recv_key.get(core_key, wqe.payload_bytes)
        if wqe.timeline.transport_retired_at_ps is not None:
            lifecycle_events.append(
                (
                    wqe.timeline.transport_retired_at_ps,
                    0,
                    index,
                    StructuralWqeLifecycleRecord(
                        key=core_key,
                        event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
                        timestamp_ps=wqe.timeline.transport_retired_at_ps,
                        completion_status=status,
                        completed_bytes=done_bytes,
                    ),
                )
            )
        if wqe.timeline.cqe_visible_at_ps is not None:
            assert wqe.cqe_sequence is not None
            assert wqe.cq_producer_index is not None
            lifecycle_events.append(
                (
                    wqe.timeline.cqe_visible_at_ps,
                    1,
                    index,
                    StructuralWqeLifecycleRecord(
                        key=core_key,
                        event_kind=StructuralWqeEventKind.CQE_VISIBLE,
                        timestamp_ps=wqe.timeline.cqe_visible_at_ps,
                        completion_status=status,
                        completion_queue_ref=cq_ref,
                        cqe_sequence=wqe.cqe_sequence,
                        cq_producer_index=wqe.cq_producer_index,
                        completed_bytes=done_bytes,
                    ),
                )
            )
        if wqe.timeline.polled_at_ps is not None:
            assert wqe.cq_consume_sequence is not None
            lifecycle_events.append(
                (
                    wqe.timeline.polled_at_ps,
                    2,
                    index,
                    StructuralWqeLifecycleRecord(
                        key=core_key,
                        event_kind=StructuralWqeEventKind.CQ_POLLED,
                        timestamp_ps=wqe.timeline.polled_at_ps,
                        completion_queue_ref=cq_ref,
                        cq_consume_sequence=wqe.cq_consume_sequence,
                    ),
                )
            )
        if (
            core_key.wq_kind is StructuralWqKind.SEND
            and wqe.timeline.sq_reclaimed_at_ps is not None
        ):
            reclaim_ts = wqe.timeline.sq_reclaimed_at_ps
            if wqe.sq_reclaim_reason is not None:
                reason = SqReclaimReason(wqe.sq_reclaim_reason)
                reclaimed_by = (
                    StructuralWqeKey(
                        session_id=core_key.session_id,
                        endpoint=core_key.endpoint,
                        wq_kind=StructuralWqKind.SEND,
                        wq_id=core_key.wq_id,
                        post_sequence=wqe.reclaimed_by_post_sequence,
                    )
                    if wqe.reclaimed_by_post_sequence is not None
                    else None
                )
            elif wqe.timeline.polled_at_ps is not None:
                reason = SqReclaimReason.SIGNALED_CQ_POLL
                reclaimed_by = None
            else:
                sq_group = (core_key.session_id, core_key.endpoint, core_key.wq_id)
                candidates = [
                    later_key
                    for post_seq, poll_ts, later_key in polled_senders_by_sq.get(
                        sq_group, []
                    )
                    if post_seq > core_key.post_sequence and poll_ts <= reclaim_ts
                ]
                if candidates:
                    reason = SqReclaimReason.LATER_SIGNALED_CQ_POLL
                    reclaimed_by = candidates[0]
                else:
                    reason = SqReclaimReason.MODELED_DRAIN
                    reclaimed_by = None
            lifecycle_events.append(
                (
                    reclaim_ts,
                    3,
                    index,
                    StructuralWqeLifecycleRecord(
                        key=core_key,
                        event_kind=StructuralWqeEventKind.SQ_RECLAIMED,
                        timestamp_ps=reclaim_ts,
                        reclaim_reason=reason,
                        reclaimed_by_key=reclaimed_by,
                    ),
                )
            )

    lifecycle_events.sort(key=lambda item: (item[0], item[1], item[2]))
    bookkeeper.extend(item[3] for item in lifecycle_events)
    return bookkeeper.snapshot()
