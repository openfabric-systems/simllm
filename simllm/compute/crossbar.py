"""Contention-free point-to-point streaming crossbar for xPU subsystems (COMP-49).

The xPU device is composed from five subsystem classes:

1. ``hardware_scheduler`` (SM and warp scheduling / instruction issue),
2. ``hbm`` (global HBM memory service),
3. ``copy_engine`` (DMA copy engines),
4. ``pcie_host_port`` (host-link PCIe or C2C ports), and
5. ``scale_up_port`` (peer-link NVLink, xGMI, or UALink ports).

Unlike the RNIC's NoC-like signal-slot bus (BACK-53), the GPU interconnect has
no shared bus and no NoC arbitration: subsystems communicate over dedicated
point-to-point streaming FIFO lanes. A producer pushes typed work descriptors
into its ``(source -> destination)`` lane, and the destination consumes them
from the far end in strict FIFO order. Every crossing emits paired ``push`` and
``consume`` observability events while adding zero cycles and zero picoseconds
of interconnect delay and owning no calibration coefficients, resource
registries, or service-model fits.
"""

from __future__ import annotations

import itertools
import json
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

XPU_CROSSBAR_IMPLEMENTATION = "simllm-xpu-crossbar-v1"
XPU_CROSSBAR_CONFIG_VERSION = 1
XPU_CROSSBAR_EVENT_SCHEMA = "simllm-xpu-crossbar-event-v1"

_PS_PER_SECOND = 1_000_000_000_000
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_COPY_DIRECTIONS = frozenset(
    {
        "host_to_device",
        "device_to_host",
        "device_to_device",
        "peer_to_peer",
    }
)
_VALID_COPY_SEGMENTS = frozenset({"ingress", "egress"})
_FORBIDDEN_CALIBRATION_KEYS = frozenset(
    {
        "bandwidth_bytes_per_cycle",
        "bandwidth_bps",
        "latency_cycles",
        "latency_ps",
        "calibration_coefficients",
        "resource_registry",
        "service_fit",
    }
)


class XpuSubsystemKind(str, Enum):
    """Canonical subsystem classes of a composed xPU device."""

    HARDWARE_SCHEDULER = "hardware_scheduler"
    HBM = "hbm"
    COPY_ENGINE = "copy_engine"
    PCIE_HOST_PORT = "pcie_host_port"
    SCALE_UP_PORT = "scale_up_port"


class XpuCrossbarApplicability(str, Enum):
    """Whether the composed xPU crossbar module is live."""

    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"


class XpuCrossbarEventPhase(str, Enum):
    """Lifecycle boundary of one work-descriptor lane crossing."""

    PUSH = "push"
    CONSUME = "consume"


@dataclass(frozen=True, kw_only=True)
class XpuCrossbarConfig:
    """Versioned configuration for an xPU streaming crossbar.

    The crossbar owns zero calibration coefficients, bandwidth rates, or
    latency terms; passing any timing or calibration parameter fails closed.
    """

    version: int = XPU_CROSSBAR_CONFIG_VERSION
    enabled: bool = True
    record_events: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int):
            raise TypeError("version must be an integer")
        if self.version != XPU_CROSSBAR_CONFIG_VERSION:
            raise ValueError(
                f"xPU crossbar config version {self.version!r} is not supported; "
                f"this build implements version {XPU_CROSSBAR_CONFIG_VERSION}"
            )
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a bool")
        if not isinstance(self.record_events, bool):
            raise TypeError("record_events must be a bool")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> XpuCrossbarConfig:
        if not isinstance(raw, Mapping):
            raise TypeError("raw crossbar config must be a mapping")
        forbidden = sorted(set(raw.keys()) & _FORBIDDEN_CALIBRATION_KEYS)
        if forbidden:
            joined = ", ".join(forbidden)
            raise ValueError(
                f"xPU crossbar config rejects calibration or timing parameter(s) "
                f"({joined}); COMP-49 crossbar lanes are contention-free and own "
                "no calibration coefficients, resource registry, or service rates"
            )
        unknown = sorted(set(raw.keys()) - {"version", "enabled", "record_events"})
        if unknown:
            joined = ", ".join(unknown)
            raise ValueError(f"unknown xPU crossbar config field(s): {joined}")
        return cls(
            version=raw.get("version", XPU_CROSSBAR_CONFIG_VERSION),
            enabled=raw.get("enabled", True),
            record_events=raw.get("record_events", True),
        )


@dataclass(frozen=True, kw_only=True)
class XpuSubsystemEndpoint:
    """One addressed subsystem attachment on an xPU crossbar."""

    kind: XpuSubsystemKind
    instance_id: str

    def __post_init__(self) -> None:
        _require_enum("kind", self.kind, XpuSubsystemKind)
        _require_text("instance_id", self.instance_id)
        if "->" in self.instance_id or ":" in self.instance_id:
            raise ValueError(
                f"endpoint instance_id {self.instance_id!r} must not contain ':' or '->'"
            )

    @property
    def endpoint_id(self) -> str:
        return f"{self.kind.value}:{self.instance_id}"


@dataclass(frozen=True, kw_only=True)
class XpuHbmAccessDescriptor:
    """Work descriptor streamed from hardware scheduler to HBM."""

    descriptor_id: str
    task_id: str
    sm_id: int
    block_id: int
    warp_id: int
    opcode: str
    requested_bytes: int
    transacted_bytes: int

    def __post_init__(self) -> None:
        _require_text("descriptor_id", self.descriptor_id)
        _require_text("task_id", self.task_id)
        _require_nonnegative_int("sm_id", self.sm_id)
        _require_nonnegative_int("block_id", self.block_id)
        _require_nonnegative_int("warp_id", self.warp_id)
        _require_text("opcode", self.opcode)
        _require_positive_int("requested_bytes", self.requested_bytes)
        _require_positive_int("transacted_bytes", self.transacted_bytes)

    @property
    def descriptor_kind(self) -> str:
        return "hbm_access"

    @property
    def byte_count(self) -> int:
        return self.transacted_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "descriptor_id": self.descriptor_id,
            "kind": self.descriptor_kind,
            "opcode": self.opcode,
            "requested_bytes": self.requested_bytes,
            "sm_id": self.sm_id,
            "task_id": self.task_id,
            "transacted_bytes": self.transacted_bytes,
            "warp_id": self.warp_id,
        }


@dataclass(frozen=True, kw_only=True)
class XpuPeerStoreDescriptor:
    """Work descriptor streamed from hardware scheduler to a scale-up peer port."""

    descriptor_id: str
    task_id: str
    sm_id: int
    block_id: int
    warp_id: int
    opcode: str
    port_id: str
    requested_bytes: int
    transacted_bytes: int

    def __post_init__(self) -> None:
        _require_text("descriptor_id", self.descriptor_id)
        _require_text("task_id", self.task_id)
        _require_nonnegative_int("sm_id", self.sm_id)
        _require_nonnegative_int("block_id", self.block_id)
        _require_nonnegative_int("warp_id", self.warp_id)
        _require_text("opcode", self.opcode)
        _require_text("port_id", self.port_id)
        _require_positive_int("requested_bytes", self.requested_bytes)
        _require_positive_int("transacted_bytes", self.transacted_bytes)

    @property
    def descriptor_kind(self) -> str:
        return "peer_store"

    @property
    def byte_count(self) -> int:
        return self.transacted_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "descriptor_id": self.descriptor_id,
            "kind": self.descriptor_kind,
            "opcode": self.opcode,
            "port_id": self.port_id,
            "requested_bytes": self.requested_bytes,
            "sm_id": self.sm_id,
            "task_id": self.task_id,
            "transacted_bytes": self.transacted_bytes,
            "warp_id": self.warp_id,
        }


@dataclass(frozen=True, kw_only=True)
class XpuCopySegmentDescriptor:
    """One inter-subsystem hop of a copy-engine DMA transfer."""

    descriptor_id: str
    transfer_id: str
    engine_id: str
    direction: str
    segment_role: str
    port_id: str
    bytes: int

    def __post_init__(self) -> None:
        _require_text("descriptor_id", self.descriptor_id)
        _require_text("transfer_id", self.transfer_id)
        _require_text("engine_id", self.engine_id)
        direction_val = (
            self.direction.value
            if isinstance(self.direction, Enum)
            else self.direction
        )
        if (
            not isinstance(direction_val, str)
            or direction_val not in _VALID_COPY_DIRECTIONS
        ):
            raise ValueError(
                f"direction must be one of {sorted(_VALID_COPY_DIRECTIONS)}, "
                f"got {self.direction!r}"
            )
        object.__setattr__(self, "direction", direction_val)
        if (
            not isinstance(self.segment_role, str)
            or self.segment_role not in _VALID_COPY_SEGMENTS
        ):
            raise ValueError(
                f"segment_role must be 'ingress' or 'egress', got {self.segment_role!r}"
            )
        if not isinstance(self.port_id, str):
            raise TypeError("port_id must be a string")
        _require_positive_int("bytes", self.bytes)

    @property
    def descriptor_kind(self) -> str:
        return "copy_segment"

    @property
    def byte_count(self) -> int:
        return self.bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "bytes": self.bytes,
            "descriptor_id": self.descriptor_id,
            "direction": self.direction,
            "engine_id": self.engine_id,
            "kind": self.descriptor_kind,
            "port_id": self.port_id,
            "segment_role": self.segment_role,
            "transfer_id": self.transfer_id,
        }


@dataclass(frozen=True, kw_only=True)
class XpuResourceVectorDescriptor:
    """Typed resource-vector demand descriptor transported across a crossbar lane.

    Carries aligned integer demands and known-mask bits referencing an external
    registry SHA-256 without embedding any capacity rate or calibration fit.
    """

    descriptor_id: str
    subject_key: str
    epoch_index: int
    registry_sha256: str
    device_kind_id: str
    values: tuple[int, ...]
    known_mask: tuple[bool, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", tuple(self.values))
        object.__setattr__(self, "known_mask", tuple(self.known_mask))
        _require_text("descriptor_id", self.descriptor_id)
        _require_text("subject_key", self.subject_key)
        _require_nonnegative_int("epoch_index", self.epoch_index)
        if (
            not isinstance(self.registry_sha256, str)
            or _SHA256_RE.match(self.registry_sha256) is None
        ):
            raise ValueError(
                "registry_sha256 must be a 64-character lowercase hexadecimal digest"
            )
        _require_text("device_kind_id", self.device_kind_id)
        if not self.values:
            raise ValueError("resource-vector values must be non-empty")
        if len(self.values) != len(self.known_mask):
            raise ValueError(
                f"resource-vector values length ({len(self.values)}) must equal "
                f"known_mask length ({len(self.known_mask)})"
            )
        for index, (val, known) in enumerate(
            zip(self.values, self.known_mask, strict=True)
        ):
            if not isinstance(known, bool):
                raise TypeError(f"known_mask[{index}] must be a bool")
            _require_nonnegative_int(f"values[{index}]", val)
            if not known and val != 0:
                raise ValueError(
                    f"unknown axis at index {index} must carry canonical 0 placeholder, "
                    f"got {val}"
                )

    @property
    def descriptor_kind(self) -> str:
        return "resource_vector"

    @property
    def byte_count(self) -> int:
        return 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "descriptor_id": self.descriptor_id,
            "device_kind_id": self.device_kind_id,
            "epoch_index": self.epoch_index,
            "kind": self.descriptor_kind,
            "known_mask": list(self.known_mask),
            "registry_sha256": self.registry_sha256,
            "subject_key": self.subject_key,
            "values": list(self.values),
        }


XpuWorkDescriptor = (
    XpuHbmAccessDescriptor
    | XpuPeerStoreDescriptor
    | XpuCopySegmentDescriptor
    | XpuResourceVectorDescriptor
)


def xpu_descriptor_from_dict(raw: Mapping[str, Any]) -> XpuWorkDescriptor:
    if not isinstance(raw, Mapping):
        raise TypeError("descriptor payload must be a mapping")
    forbidden = sorted(set(raw.keys()) & _FORBIDDEN_CALIBRATION_KEYS)
    if forbidden:
        raise ValueError(
            f"descriptor payload rejects calibration or rate field(s): {forbidden}"
        )
    kind = raw.get("kind")
    if kind == "hbm_access":
        return XpuHbmAccessDescriptor(
            descriptor_id=raw["descriptor_id"],
            task_id=raw["task_id"],
            sm_id=raw["sm_id"],
            block_id=raw["block_id"],
            warp_id=raw["warp_id"],
            opcode=raw["opcode"],
            requested_bytes=raw["requested_bytes"],
            transacted_bytes=raw["transacted_bytes"],
        )
    if kind == "peer_store":
        return XpuPeerStoreDescriptor(
            descriptor_id=raw["descriptor_id"],
            task_id=raw["task_id"],
            sm_id=raw["sm_id"],
            block_id=raw["block_id"],
            warp_id=raw["warp_id"],
            opcode=raw["opcode"],
            port_id=raw["port_id"],
            requested_bytes=raw["requested_bytes"],
            transacted_bytes=raw["transacted_bytes"],
        )
    if kind == "copy_segment":
        return XpuCopySegmentDescriptor(
            descriptor_id=raw["descriptor_id"],
            transfer_id=raw["transfer_id"],
            engine_id=raw["engine_id"],
            direction=raw["direction"],
            segment_role=raw["segment_role"],
            port_id=raw["port_id"],
            bytes=raw["bytes"],
        )
    if kind == "resource_vector":
        return XpuResourceVectorDescriptor(
            descriptor_id=raw["descriptor_id"],
            subject_key=raw["subject_key"],
            epoch_index=raw["epoch_index"],
            registry_sha256=raw["registry_sha256"],
            device_kind_id=raw["device_kind_id"],
            values=tuple(raw["values"]),
            known_mask=tuple(raw["known_mask"]),
        )
    raise ValueError(f"unknown xPU work descriptor kind {kind!r}")


@dataclass(frozen=True, kw_only=True)
class XpuCrossbarEvent:
    """Immutable observability record emitted on each lane push or consume."""

    schema: str = XPU_CROSSBAR_EVENT_SCHEMA
    event_id: int
    device_id: str
    lane_id: str
    source_endpoint: str
    destination_endpoint: str
    source_subsystem: str
    destination_subsystem: str
    phase: XpuCrossbarEventPhase
    cycle: int
    clock_hz: int
    timestamp_ps: int
    lane_fifo_depth_after: int
    pushed_cycle: int
    lane_wait_cycles: int
    service_end_cycle: int | None = None
    completion_cycle: int | None = None
    descriptor: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.schema != XPU_CROSSBAR_EVENT_SCHEMA:
            raise ValueError(
                f"expected crossbar event schema {XPU_CROSSBAR_EVENT_SCHEMA!r}, "
                f"got {self.schema!r}"
            )
        _require_nonnegative_int("event_id", self.event_id)
        _require_text("device_id", self.device_id)
        _require_text("lane_id", self.lane_id)
        _require_text("source_endpoint", self.source_endpoint)
        _require_text("destination_endpoint", self.destination_endpoint)
        _require_text("source_subsystem", self.source_subsystem)
        _require_text("destination_subsystem", self.destination_subsystem)
        _require_enum("phase", self.phase, XpuCrossbarEventPhase)
        _require_nonnegative_int("cycle", self.cycle)
        _require_positive_int("clock_hz", self.clock_hz)
        _require_nonnegative_int("timestamp_ps", self.timestamp_ps)
        _require_nonnegative_int("lane_fifo_depth_after", self.lane_fifo_depth_after)
        _require_nonnegative_int("pushed_cycle", self.pushed_cycle)
        _require_nonnegative_int("lane_wait_cycles", self.lane_wait_cycles)
        if self.cycle < self.pushed_cycle:
            raise ValueError("event cycle cannot precede pushed_cycle")
        if self.phase is XpuCrossbarEventPhase.PUSH:
            if self.lane_wait_cycles != 0:
                raise ValueError("push event must carry lane_wait_cycles == 0")
            if self.service_end_cycle is not None or self.completion_cycle is not None:
                raise ValueError(
                    "push event cannot carry service_end_cycle or completion_cycle"
                )
        else:
            if self.lane_wait_cycles != self.cycle - self.pushed_cycle:
                raise ValueError("consume lane_wait_cycles must equal cycle - pushed_cycle")
            if self.service_end_cycle is None or self.completion_cycle is None:
                raise ValueError(
                    "consume event requires service_end_cycle and completion_cycle"
                )
            _require_nonnegative_int("service_end_cycle", self.service_end_cycle)
            _require_nonnegative_int("completion_cycle", self.completion_cycle)
            if self.service_end_cycle < self.cycle:
                raise ValueError("service_end_cycle cannot precede consume cycle")
            if self.completion_cycle < self.service_end_cycle:
                raise ValueError("completion_cycle cannot precede service_end_cycle")
        parsed = xpu_descriptor_from_dict(self.descriptor)
        object.__setattr__(self, "descriptor", parsed.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "clock_hz": self.clock_hz,
            "completion_cycle": self.completion_cycle,
            "cycle": self.cycle,
            "descriptor": dict(self.descriptor),
            "destination_endpoint": self.destination_endpoint,
            "destination_subsystem": self.destination_subsystem,
            "device_id": self.device_id,
            "event_id": self.event_id,
            "lane_fifo_depth_after": self.lane_fifo_depth_after,
            "lane_id": self.lane_id,
            "lane_wait_cycles": self.lane_wait_cycles,
            "phase": self.phase.value,
            "pushed_cycle": self.pushed_cycle,
            "schema": self.schema,
            "service_end_cycle": self.service_end_cycle,
            "source_endpoint": self.source_endpoint,
            "source_subsystem": self.source_subsystem,
            "timestamp_ps": self.timestamp_ps,
        }


def xpu_crossbar_event_to_json(event: XpuCrossbarEvent) -> str:
    if not isinstance(event, XpuCrossbarEvent):
        raise TypeError("event must be an XpuCrossbarEvent")
    return json.dumps(event.to_dict(), sort_keys=True)


def xpu_crossbar_event_from_json(text: str) -> XpuCrossbarEvent:
    if not isinstance(text, str):
        raise TypeError("text must be a JSON string")
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise TypeError("crossbar event JSON must decode to an object")
    expected_keys = {
        "clock_hz",
        "completion_cycle",
        "cycle",
        "descriptor",
        "destination_endpoint",
        "destination_subsystem",
        "device_id",
        "event_id",
        "lane_fifo_depth_after",
        "lane_id",
        "lane_wait_cycles",
        "phase",
        "pushed_cycle",
        "schema",
        "service_end_cycle",
        "source_endpoint",
        "source_subsystem",
        "timestamp_ps",
    }
    extra = sorted(set(raw.keys()) - expected_keys)
    missing = sorted(expected_keys - set(raw.keys()))
    if extra or missing:
        raise ValueError(
            f"malformed crossbar event keys (missing={missing}, extra={extra})"
        )
    try:
        phase = XpuCrossbarEventPhase(raw["phase"])
    except Exception as exc:
        raise ValueError(f"invalid crossbar event phase {raw['phase']!r}") from exc
    return XpuCrossbarEvent(
        schema=raw["schema"],
        event_id=raw["event_id"],
        device_id=raw["device_id"],
        lane_id=raw["lane_id"],
        source_endpoint=raw["source_endpoint"],
        destination_endpoint=raw["destination_endpoint"],
        source_subsystem=raw["source_subsystem"],
        destination_subsystem=raw["destination_subsystem"],
        phase=phase,
        cycle=raw["cycle"],
        clock_hz=raw["clock_hz"],
        timestamp_ps=raw["timestamp_ps"],
        lane_fifo_depth_after=raw["lane_fifo_depth_after"],
        pushed_cycle=raw["pushed_cycle"],
        lane_wait_cycles=raw["lane_wait_cycles"],
        service_end_cycle=raw["service_end_cycle"],
        completion_cycle=raw["completion_cycle"],
        descriptor=raw["descriptor"],
    )


@dataclass(frozen=True, kw_only=True)
class XpuCrossbarLaneSummary:
    """Read-only per-lane descriptor, byte, and FIFO backlog counters."""

    lane_id: str
    source_endpoint: str
    destination_endpoint: str
    source_subsystem: str
    destination_subsystem: str
    pushed_descriptors: int
    consumed_descriptors: int
    in_flight_descriptors: int
    peak_fifo_depth: int
    transacted_bytes: int
    total_lane_wait_cycles: int
    max_lane_wait_cycles: int


@dataclass
class _InFlightEntry:
    descriptor: XpuWorkDescriptor
    pushed_cycle: int
    clock_hz: int
    scheduled_consume_cycle: int | None = None
    scheduled_service_end_cycle: int | None = None
    scheduled_completion_cycle: int | None = None


class XpuCrossbarLane:
    """One dedicated point-to-point FIFO streaming lane between two subsystems."""

    def __init__(
        self,
        source: XpuSubsystemEndpoint,
        destination: XpuSubsystemEndpoint,
    ) -> None:
        if not isinstance(source, XpuSubsystemEndpoint):
            raise TypeError("source must be an XpuSubsystemEndpoint")
        if not isinstance(destination, XpuSubsystemEndpoint):
            raise TypeError("destination must be an XpuSubsystemEndpoint")
        if source == destination:
            raise ValueError(
                f"self-loop crossbar lane {source.endpoint_id!r} -> "
                f"{destination.endpoint_id!r} is forbidden; inter-subsystem "
                "crossbar lanes must connect two distinct endpoints"
            )
        self.source = source
        self.destination = destination
        self.lane_id = f"{source.endpoint_id}->{destination.endpoint_id}"
        self._fifo: deque[_InFlightEntry] = deque()
        self._last_push_cycle: int = 0
        self._pushed_descriptors: int = 0
        self._consumed_descriptors: int = 0
        self._peak_fifo_depth: int = 0
        self._transacted_bytes: int = 0
        self._total_lane_wait_cycles: int = 0
        self._max_lane_wait_cycles: int = 0

    @property
    def in_flight_count(self) -> int:
        return len(self._fifo)

    def summary(self) -> XpuCrossbarLaneSummary:
        return XpuCrossbarLaneSummary(
            lane_id=self.lane_id,
            source_endpoint=self.source.endpoint_id,
            destination_endpoint=self.destination.endpoint_id,
            source_subsystem=self.source.kind.value,
            destination_subsystem=self.destination.kind.value,
            pushed_descriptors=self._pushed_descriptors,
            consumed_descriptors=self._consumed_descriptors,
            in_flight_descriptors=len(self._fifo),
            peak_fifo_depth=self._peak_fifo_depth,
            transacted_bytes=self._transacted_bytes,
            total_lane_wait_cycles=self._total_lane_wait_cycles,
            max_lane_wait_cycles=self._max_lane_wait_cycles,
        )

    def reset(self) -> None:
        self._fifo.clear()
        self._last_push_cycle = 0
        self._pushed_descriptors = 0
        self._consumed_descriptors = 0
        self._peak_fifo_depth = 0
        self._transacted_bytes = 0
        self._total_lane_wait_cycles = 0
        self._max_lane_wait_cycles = 0


class XpuStreamingCrossbar:
    """Point-to-point streaming crossbar connecting an xPU's subsystems."""

    def __init__(
        self,
        *,
        device_id: str,
        config: XpuCrossbarConfig | None = None,
        endpoints: Iterable[XpuSubsystemEndpoint],
        lanes: Iterable[tuple[XpuSubsystemEndpoint, XpuSubsystemEndpoint]],
        default_clock_hz: int,
    ) -> None:
        _require_text("device_id", device_id)
        if config is None:
            config = XpuCrossbarConfig()
        if not isinstance(config, XpuCrossbarConfig):
            raise TypeError("config must be an XpuCrossbarConfig")
        _require_positive_int("default_clock_hz", default_clock_hz)
        self.device_id = device_id
        self.config = config
        self.default_clock_hz = default_clock_hz
        self.applicability = (
            XpuCrossbarApplicability.APPLICABLE
            if config.enabled
            else XpuCrossbarApplicability.NOT_APPLICABLE
        )

        endpoint_tuple = tuple(endpoints)
        if not endpoint_tuple:
            raise ValueError("crossbar requires at least one subsystem endpoint")
        seen_ep: dict[str, XpuSubsystemEndpoint] = {}
        for ep in endpoint_tuple:
            if not isinstance(ep, XpuSubsystemEndpoint):
                raise TypeError("endpoints must contain XpuSubsystemEndpoint records")
            if ep.endpoint_id in seen_ep:
                raise ValueError(
                    f"device {device_id!r} crossbar declares duplicate endpoint "
                    f"{ep.endpoint_id!r}"
                )
            seen_ep[ep.endpoint_id] = ep
        self._endpoints = seen_ep

        lanes_by_id: dict[str, XpuCrossbarLane] = {}
        for src, dst in lanes:
            if not isinstance(src, XpuSubsystemEndpoint) or not isinstance(
                dst, XpuSubsystemEndpoint
            ):
                raise TypeError("lane endpoints must be XpuSubsystemEndpoint records")
            if (
                src.endpoint_id not in self._endpoints
                or dst.endpoint_id not in self._endpoints
            ):
                raise ValueError(
                    f"crossbar lane {src.endpoint_id!r} -> {dst.endpoint_id!r} "
                    "references an unregistered subsystem endpoint"
                )
            lane = XpuCrossbarLane(src, dst)
            if lane.lane_id in lanes_by_id:
                raise ValueError(f"duplicate crossbar lane {lane.lane_id!r}")
            lanes_by_id[lane.lane_id] = lane
        self._lanes = lanes_by_id
        self._events: list[XpuCrossbarEvent] = []
        self._epoch_offsets: list[int] = [0]
        self._next_event_id: int = 0
        self._next_descriptor_seq: int = 0

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def endpoints(self) -> tuple[XpuSubsystemEndpoint, ...]:
        return tuple(self._endpoints.values())

    @property
    def lane_ids(self) -> tuple[str, ...]:
        return tuple(self._lanes.keys())

    def next_descriptor_id(self, prefix: str) -> str:
        seq = self._next_descriptor_seq
        self._next_descriptor_seq += 1
        return f"{prefix}:{seq}"

    def _require_enabled(self) -> None:
        if not self.config.enabled:
            raise ValueError(
                f"xPU crossbar on device {self.device_id!r} is disabled "
                f"(applicability={self.applicability.value!r}); a disabled "
                "crossbar keeps its interface inert and rejects lane requests"
            )

    def lane(self, lane_id: str) -> XpuCrossbarLane:
        self._require_enabled()
        try:
            return self._lanes[lane_id]
        except KeyError:
            raise KeyError(
                f"device {self.device_id!r} crossbar declares no lane {lane_id!r}"
            ) from None

    def push(
        self,
        lane_id: str,
        descriptor: XpuWorkDescriptor,
        *,
        cycle: int,
        clock_hz: int | None = None,
        scheduled_consume_cycle: int | None = None,
        scheduled_service_end_cycle: int | None = None,
        scheduled_completion_cycle: int | None = None,
    ) -> None:
        """Push one typed descriptor into a dedicated point-to-point lane."""

        self._require_enabled()
        if not isinstance(
            descriptor,
            (
                XpuHbmAccessDescriptor,
                XpuPeerStoreDescriptor,
                XpuCopySegmentDescriptor,
                XpuResourceVectorDescriptor,
            ),
        ):
            raise TypeError("descriptor must be a typed XpuWorkDescriptor")
        _require_nonnegative_int("cycle", cycle)
        resolved_clock = self.default_clock_hz if clock_hz is None else clock_hz
        _require_positive_int("clock_hz", resolved_clock)
        lane = self.lane(lane_id)
        if lane._pushed_descriptors > 0 and cycle < lane._last_push_cycle:
            raise ValueError(
                f"lane {lane_id!r} push cycle {cycle} regresses below previous "
                f"push cycle {lane._last_push_cycle}"
            )
        if scheduled_consume_cycle is not None:
            _require_nonnegative_int("scheduled_consume_cycle", scheduled_consume_cycle)
            if scheduled_consume_cycle < cycle:
                raise ValueError(
                    f"scheduled_consume_cycle ({scheduled_consume_cycle}) cannot "
                    f"precede push cycle ({cycle})"
                )
        entry = _InFlightEntry(
            descriptor=descriptor,
            pushed_cycle=cycle,
            clock_hz=resolved_clock,
            scheduled_consume_cycle=scheduled_consume_cycle,
            scheduled_service_end_cycle=scheduled_service_end_cycle,
            scheduled_completion_cycle=scheduled_completion_cycle,
        )
        lane._fifo.append(entry)
        lane._last_push_cycle = cycle
        lane._pushed_descriptors += 1
        lane._transacted_bytes += descriptor.byte_count
        depth = len(lane._fifo)
        lane._peak_fifo_depth = max(lane._peak_fifo_depth, depth)
        if self.config.record_events:
            self._events.append(
                XpuCrossbarEvent(
                    event_id=self._alloc_event_id(),
                    device_id=self.device_id,
                    lane_id=lane.lane_id,
                    source_endpoint=lane.source.endpoint_id,
                    destination_endpoint=lane.destination.endpoint_id,
                    source_subsystem=lane.source.kind.value,
                    destination_subsystem=lane.destination.kind.value,
                    phase=XpuCrossbarEventPhase.PUSH,
                    cycle=cycle,
                    clock_hz=resolved_clock,
                    timestamp_ps=_cycles_to_ps(cycle, resolved_clock),
                    lane_fifo_depth_after=depth,
                    pushed_cycle=cycle,
                    lane_wait_cycles=0,
                    descriptor=descriptor.to_dict(),
                )
            )

    def consume(
        self,
        lane_id: str,
        *,
        cycle: int,
        service_end_cycle: int | None = None,
        completion_cycle: int | None = None,
    ) -> XpuWorkDescriptor:
        """Consume the head descriptor from a dedicated lane in FIFO order."""

        self._require_enabled()
        _require_nonnegative_int("cycle", cycle)
        lane = self.lane(lane_id)
        if not lane._fifo:
            raise ValueError(
                f"cannot consume from empty crossbar lane {lane_id!r} at cycle {cycle}"
            )
        head = lane._fifo[0]
        if cycle < head.pushed_cycle:
            raise ValueError(
                f"acausal consume on lane {lane_id!r}: consume cycle {cycle} "
                f"precedes pushed_cycle {head.pushed_cycle}"
            )
        resolved_end = cycle if service_end_cycle is None else service_end_cycle
        _require_nonnegative_int("service_end_cycle", resolved_end)
        if resolved_end < cycle:
            raise ValueError("service_end_cycle cannot precede consume cycle")
        resolved_comp = (
            resolved_end if completion_cycle is None else completion_cycle
        )
        _require_nonnegative_int("completion_cycle", resolved_comp)
        if resolved_comp < resolved_end:
            raise ValueError("completion_cycle cannot precede service_end_cycle")

        lane._fifo.popleft()
        wait = cycle - head.pushed_cycle
        lane._consumed_descriptors += 1
        lane._total_lane_wait_cycles += wait
        lane._max_lane_wait_cycles = max(lane._max_lane_wait_cycles, wait)
        depth = len(lane._fifo)
        if self.config.record_events:
            self._events.append(
                XpuCrossbarEvent(
                    event_id=self._alloc_event_id(),
                    device_id=self.device_id,
                    lane_id=lane.lane_id,
                    source_endpoint=lane.source.endpoint_id,
                    destination_endpoint=lane.destination.endpoint_id,
                    source_subsystem=lane.source.kind.value,
                    destination_subsystem=lane.destination.kind.value,
                    phase=XpuCrossbarEventPhase.CONSUME,
                    cycle=cycle,
                    clock_hz=head.clock_hz,
                    timestamp_ps=_cycles_to_ps(cycle, head.clock_hz),
                    lane_fifo_depth_after=depth,
                    pushed_cycle=head.pushed_cycle,
                    lane_wait_cycles=wait,
                    service_end_cycle=resolved_end,
                    completion_cycle=resolved_comp,
                    descriptor=head.descriptor.to_dict(),
                )
            )
        return head.descriptor

    def drain_scheduled(self, *, up_to_cycle: int | None = None) -> None:
        """Drain scheduled FIFO heads across lanes in globally monotonic cycle order."""

        if not self.config.enabled:
            return
        while True:
            best_cycle: int | None = None
            best_lane_id: str | None = None
            for lane_id, lane in self._lanes.items():
                if not lane._fifo:
                    continue
                head = lane._fifo[0]
                if head.scheduled_consume_cycle is None:
                    continue
                if up_to_cycle is not None and head.scheduled_consume_cycle > up_to_cycle:
                    continue
                if best_cycle is None or head.scheduled_consume_cycle < best_cycle:
                    best_cycle = head.scheduled_consume_cycle
                    best_lane_id = lane_id
            if best_lane_id is None or best_cycle is None:
                break
            head = self._lanes[best_lane_id]._fifo[0]
            self.consume(
                best_lane_id,
                cycle=best_cycle,
                service_end_cycle=head.scheduled_service_end_cycle,
                completion_cycle=head.scheduled_completion_cycle,
            )

    def events(self) -> tuple[XpuCrossbarEvent, ...]:
        return tuple(self._events)

    def events_by_epoch(self) -> tuple[tuple[XpuCrossbarEvent, ...], ...]:
        """Return recorded events partitioned by isolated replay epoch."""

        if not self._events:
            return ()
        bounds = [*self._epoch_offsets, len(self._events)]
        slices: list[tuple[XpuCrossbarEvent, ...]] = []
        for start, end in itertools.pairwise(bounds):
            if end > start:
                slices.append(tuple(self._events[start:end]))
        return tuple(slices)

    def lane_summaries(self) -> tuple[XpuCrossbarLaneSummary, ...]:
        return tuple(lane.summary() for lane in self._lanes.values())

    def begin_replay_epoch(self) -> None:
        """Start a fresh local-cycle-0 replay epoch once all lanes are drained."""

        if not self.config.enabled:
            return
        undrained = [
            lane_id for lane_id, lane in self._lanes.items() if lane._fifo
        ]
        if undrained:
            raise ValueError(
                f"cannot begin a new crossbar replay epoch while lane(s) "
                f"{undrained} still hold in-flight descriptors"
            )
        for lane in self._lanes.values():
            lane._last_push_cycle = 0
        if self._events and self._epoch_offsets[-1] != len(self._events):
            self._epoch_offsets.append(len(self._events))

    def reset(self) -> None:
        for lane in self._lanes.values():
            lane.reset()
        self._events.clear()
        self._epoch_offsets = [0]
        self._next_event_id = 0
        self._next_descriptor_seq = 0

    def _alloc_event_id(self) -> int:
        eid = self._next_event_id
        self._next_event_id += 1
        return eid


def _cycles_to_ps(cycles: int, clock_hz: int) -> int:
    numerator = cycles * _PS_PER_SECOND
    return (numerator + clock_hz - 1) // clock_hz


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_enum(name: str, value: object, enum_type: type[Enum]) -> None:
    if not isinstance(value, enum_type):
        raise TypeError(f"{name} must be a {enum_type.__name__}")


def _require_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _require_nonnegative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


__all__ = [
    "XPU_CROSSBAR_CONFIG_VERSION",
    "XPU_CROSSBAR_EVENT_SCHEMA",
    "XPU_CROSSBAR_IMPLEMENTATION",
    "XpuCopySegmentDescriptor",
    "XpuCrossbarApplicability",
    "XpuCrossbarConfig",
    "XpuCrossbarEvent",
    "XpuCrossbarEventPhase",
    "XpuCrossbarLane",
    "XpuCrossbarLaneSummary",
    "XpuHbmAccessDescriptor",
    "XpuPeerStoreDescriptor",
    "XpuResourceVectorDescriptor",
    "XpuStreamingCrossbar",
    "XpuSubsystemEndpoint",
    "XpuSubsystemKind",
    "XpuWorkDescriptor",
    "xpu_crossbar_event_from_json",
    "xpu_crossbar_event_to_json",
    "xpu_descriptor_from_dict",
]
