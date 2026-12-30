"""Name-mirrored zero-time skeleton of the NCCL communication stack.

The caller supplies the only :class:`VirtualClock`. Every modeled call,
producer store, and successful consumer poll reads that clock without advancing
it. The resulting strictly versioned events are stack-internal observations,
not completion events and not a timing model.

The inter-node route follows the CPU-host proxy shape. The GPU may fill its
send FIFO before an independently invoked proxy progression loop consumes the
published work. The GPU advances send ``tail``; the proxy advances send
``head`` only after a separately injected network completion is observed. The
intra-node route stays in the collective kernel and never enters proxy, net,
verbs, doorbell, or network-completion code.

One boundary in this skeleton is where real NCCL prepares memory before any
transfer can use it: the net plugin's ``regMr`` together with the establishment
of the channel FIFO it will be posted from. :func:`ncclNetRegMr` mirrors that
boundary and *declares* the one-time registration cost of a
``(communicator, channel, buffer)`` identity. It does not spend that cost,
because this module never advances the caller's clock. The cost model and its
ledger live in :mod:`simllm.traffic.collective_registration`, and the live
charge lands in :mod:`simllm.backends.step_sink`. Registration is off by default: a communicator built without
``require_buffer_registration`` behaves exactly as before, emits exactly the
same events, and gates nothing. ``BACK-47`` names this boundary as the
``ncclNet``-shaped plugin ABI seam (``libnccl-net.so`` for NVIDIA NCCL and
``librccl-net.so`` for AMD RCCL) and registers its opt-in device-facing
packet-emission contract via :class:`NcclNetPluginSeam`, while ``COMP-15``
retains calibrated service, the receive leg, and metric projection.

The audited NCCL name mapping is recorded in ``docs/modules/compute.md``. It is
based on NVIDIA NCCL release ``v2.30.7-1``. This module mirrors names and causal
shape only and contains no copied NCCL implementation.
"""

from __future__ import annotations

import enum
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from simllm.compute.gpu_device import (
    GpuPortConfig,
    GpuPortDirection,
    GpuPortProtocol,
    GpuPortRole,
)
from simllm.compute.nccl import nccl_ring_egress_bytes
from simllm.core._wire import (
    _array,
    _boolean,
    _enum_value,
    _fields,
    _integer,
    _object,
    _optional_integer,
    _optional_string,
    _string,
    _string_tuple,
)
from simllm.core.clock import VirtualClock
from simllm.core.packet_port import (
    PacketAttemptEvent,
    PacketExtentAdmission,
    PacketExtentTerminal,
    PacketPortContext,
    PacketPortLedger,
    PacketPortSnapshot,
)

NCCL_STACK_EVENT_SCHEMA = "simllm-nccl-stack-event-v1"
NCCL_NET_PLUGIN_SEAM_SCHEMA = "simllm-nccl-net-plugin-seam-v1"
NCCL_NET_PACKET_EMISSION_SCHEMA = "simllm-nccl-net-packet-emission-v1"
NCCL_NET_REQUIRED_EXPORTS: tuple[str, ...] = ("regMr", "isend", "irecv", "test")
NCCL_NET_KNOWN_EXPORTS: tuple[str, ...] = (
    "regMr",
    "regMrDmaBuf",
    "deregMr",
    "isend",
    "irecv",
    "iflush",
    "test",
    "connect",
    "listen",
    "accept",
    "getProperties",
    "makeVDevice",
)
_ALLOWED_PORT_PROTOCOLS: dict[str, tuple[str, ...]] = {
    "rnic": ("roce_v2", "infiniband", "uec"),
    "gpu": ("nvlink", "xgmi", "ualink"),
}
_PAYLOAD_DMA_SOURCES: tuple[str, ...] = (
    "host_proxy_fifo",
    "gpu_fifo_device_offload",
)


class NcclStackEventKind(enum.Enum):
    """How one observable stack boundary transfers control or state."""

    CALL = "call"
    SIGNAL_STORE = "signal_store"
    POLL_OBSERVES = "poll_observes"


class NcclStackLane(enum.Enum):
    """Execution lane that emits one stack event."""

    CPU = "cpu"
    GPU = "gpu"
    RNIC = "rnic"


class NcclRoute(enum.Enum):
    """Physical route selected for a collective."""

    INTRA_NODE = "intra_node"
    INTER_NODE = "inter_node"


@dataclass(frozen=True)
class NcclStackEvent:
    """One immutable stack-internal observability event.

    Ring neighbors have dedicated fields. ``value`` is reserved for the
    observed counter, flag, byte count, or structural count and never encodes a
    peer. A successful poll identifies its producer by sequence.
    """

    sequence: int
    timestamp_ps: int
    kind: NcclStackEventKind
    lane: NcclStackLane
    function: str
    rank: int
    communicator_id: str
    operation_id: str | None = None
    channel_id: int | None = None
    chunk_id: int | None = None
    slot_id: int | None = None
    send_peer_rank: int | None = None
    receive_peer_rank: int | None = None
    subject: str | None = None
    value: int | None = None
    observed_signal_sequence: int | None = None

    def __post_init__(self) -> None:
        _validate_nccl_stack_event(self)

    def to_json(self) -> dict[str, Any]:
        """Return the canonical strict JSON form."""

        return nccl_stack_event_to_json(self)

    @classmethod
    def from_json(cls, value: Any) -> NcclStackEvent:
        """Parse one canonical strict JSON event."""

        return nccl_stack_event_from_json(value)


def _validate_nccl_stack_event(event: NcclStackEvent, path: str = "event") -> None:
    if not isinstance(event, NcclStackEvent):
        raise TypeError(f"{path}: expected NcclStackEvent")
    _integer(event.sequence, f"{path}.sequence", nonnegative=True)
    _integer(event.timestamp_ps, f"{path}.timestamp_ps", nonnegative=True)
    if not isinstance(event.kind, NcclStackEventKind):
        raise TypeError(f"{path}.kind: expected NcclStackEventKind")
    if not isinstance(event.lane, NcclStackLane):
        raise TypeError(f"{path}.lane: expected NcclStackLane")
    _string(event.function, f"{path}.function")
    _integer(event.rank, f"{path}.rank", nonnegative=True)
    _string(event.communicator_id, f"{path}.communicator_id")
    _optional_string(event.operation_id, f"{path}.operation_id")
    _optional_integer(event.channel_id, f"{path}.channel_id", nonnegative=True)
    _optional_integer(event.chunk_id, f"{path}.chunk_id", nonnegative=True)
    _optional_integer(event.slot_id, f"{path}.slot_id", nonnegative=True)
    _optional_integer(event.send_peer_rank, f"{path}.send_peer_rank", nonnegative=True)
    _optional_integer(
        event.receive_peer_rank,
        f"{path}.receive_peer_rank",
        nonnegative=True,
    )
    _optional_string(event.subject, f"{path}.subject")
    _optional_integer(event.value, f"{path}.value", nonnegative=True)
    observed = _optional_integer(
        event.observed_signal_sequence,
        f"{path}.observed_signal_sequence",
        nonnegative=True,
    )
    if event.kind is NcclStackEventKind.CALL:
        if observed is not None:
            raise ValueError(f"{path}: a call cannot observe a signal")
    elif event.kind is NcclStackEventKind.SIGNAL_STORE:
        if event.subject is None:
            raise ValueError(f"{path}: a signal store requires a subject")
        if observed is not None:
            raise ValueError(f"{path}: a signal store cannot observe another signal")
    else:
        if event.subject is None:
            raise ValueError(f"{path}: a poll observation requires a subject")
        if observed is None:
            raise ValueError(f"{path}: a poll observation requires its producer sequence")
        if observed >= event.sequence:
            raise ValueError(f"{path}: a poll must observe an earlier signal")


_EVENT_FIELDS = {
    "schema",
    "sequence",
    "timestamp_ps",
    "kind",
    "lane",
    "function",
    "rank",
    "communicator_id",
    "operation_id",
    "channel_id",
    "chunk_id",
    "slot_id",
    "send_peer_rank",
    "receive_peer_rank",
    "subject",
    "value",
    "observed_signal_sequence",
}


def nccl_stack_event_to_json(event: NcclStackEvent) -> dict[str, Any]:
    """Serialize one stack event with its independent version tag."""

    _validate_nccl_stack_event(event)
    return {
        "schema": NCCL_STACK_EVENT_SCHEMA,
        "sequence": event.sequence,
        "timestamp_ps": event.timestamp_ps,
        "kind": event.kind.value,
        "lane": event.lane.value,
        "function": event.function,
        "rank": event.rank,
        "communicator_id": event.communicator_id,
        "operation_id": event.operation_id,
        "channel_id": event.channel_id,
        "chunk_id": event.chunk_id,
        "slot_id": event.slot_id,
        "send_peer_rank": event.send_peer_rank,
        "receive_peer_rank": event.receive_peer_rank,
        "subject": event.subject,
        "value": event.value,
        "observed_signal_sequence": event.observed_signal_sequence,
    }


def nccl_stack_event_from_json(value: Any) -> NcclStackEvent:
    """Parse one strict simllm-nccl-stack-event-v1 object."""

    payload = _object(value, "event")
    _fields(payload, "event", required=_EVENT_FIELDS)
    schema = _string(payload["schema"], "event.schema")
    if schema != NCCL_STACK_EVENT_SCHEMA:
        raise ValueError(
            "event.schema: unsupported schema "
            f"{schema!r}; expected {NCCL_STACK_EVENT_SCHEMA!r}"
        )
    return NcclStackEvent(
        sequence=_integer(payload["sequence"], "event.sequence", nonnegative=True),
        timestamp_ps=_integer(
            payload["timestamp_ps"],
            "event.timestamp_ps",
            nonnegative=True,
        ),
        kind=_enum_value(NcclStackEventKind, payload["kind"], "event.kind"),
        lane=_enum_value(NcclStackLane, payload["lane"], "event.lane"),
        function=_string(payload["function"], "event.function"),
        rank=_integer(payload["rank"], "event.rank", nonnegative=True),
        communicator_id=_string(payload["communicator_id"], "event.communicator_id"),
        operation_id=_optional_string(payload["operation_id"], "event.operation_id"),
        channel_id=_optional_integer(
            payload["channel_id"],
            "event.channel_id",
            nonnegative=True,
        ),
        chunk_id=_optional_integer(payload["chunk_id"], "event.chunk_id", nonnegative=True),
        slot_id=_optional_integer(payload["slot_id"], "event.slot_id", nonnegative=True),
        send_peer_rank=_optional_integer(
            payload["send_peer_rank"],
            "event.send_peer_rank",
            nonnegative=True,
        ),
        receive_peer_rank=_optional_integer(
            payload["receive_peer_rank"],
            "event.receive_peer_rank",
            nonnegative=True,
        ),
        subject=_optional_string(payload["subject"], "event.subject"),
        value=_optional_integer(payload["value"], "event.value", nonnegative=True),
        observed_signal_sequence=_optional_integer(
            payload["observed_signal_sequence"],
            "event.observed_signal_sequence",
            nonnegative=True,
        ),
    )


def _poll_identity_mismatches(
    event: NcclStackEvent,
    producer: NcclStackEvent,
) -> list[str]:
    identity_fields = (
        "rank",
        "communicator_id",
        "operation_id",
        "channel_id",
        "slot_id",
        "send_peer_rank",
        "receive_peer_rank",
        "subject",
        "value",
    )
    mismatched = [
        name for name in identity_fields if getattr(event, name) != getattr(producer, name)
    ]
    if event.subject == "head_counter":
        if (
            event.chunk_id is None
            or producer.chunk_id is None
            or event.chunk_id <= producer.chunk_id
        ):
            mismatched.append("chunk_id")
    elif event.chunk_id != producer.chunk_id:
        mismatched.append("chunk_id")
    return mismatched


def validate_nccl_stack_events(events: Sequence[NcclStackEvent]) -> None:
    """Validate complete-stream order and producer-to-poll causality."""

    signals: dict[int, NcclStackEvent] = {}
    previous_timestamp = -1
    for expected_sequence, event in enumerate(events):
        _validate_nccl_stack_event(event, f"events[{expected_sequence}]")
        if event.sequence != expected_sequence:
            raise ValueError(
                f"events[{expected_sequence}].sequence: expected {expected_sequence}, "
                f"got {event.sequence}"
            )
        if event.timestamp_ps < previous_timestamp:
            raise ValueError(
                f"events[{expected_sequence}].timestamp_ps: event time moved backward"
            )
        previous_timestamp = event.timestamp_ps
        if event.kind is NcclStackEventKind.SIGNAL_STORE:
            signals[event.sequence] = event
            continue
        if event.kind is not NcclStackEventKind.POLL_OBSERVES:
            continue
        producer_sequence = event.observed_signal_sequence
        assert producer_sequence is not None
        producer = signals.get(producer_sequence)
        if producer is None:
            raise ValueError(
                f"events[{expected_sequence}]: producer sequence "
                f"{producer_sequence} is not an earlier signal store"
            )
        if event.timestamp_ps < producer.timestamp_ps:
            raise ValueError(
                f"events[{expected_sequence}]: poll time precedes its producer"
            )
        mismatched = _poll_identity_mismatches(event, producer)
        if mismatched:
            raise ValueError(
                f"events[{expected_sequence}]: poll and producer disagree on {mismatched}"
            )


def nccl_stack_events_to_json(events: Sequence[NcclStackEvent]) -> list[dict[str, Any]]:
    """Serialize a complete validated event stream."""

    validate_nccl_stack_events(events)
    return [nccl_stack_event_to_json(event) for event in events]


def nccl_stack_events_from_json(value: Any) -> tuple[NcclStackEvent, ...]:
    """Parse and validate a complete event stream."""

    events = tuple(nccl_stack_event_from_json(item) for item in _array(value, "events"))
    validate_nccl_stack_events(events)
    return events


class NcclNetPluginLibrary(enum.Enum):
    """Dynamically loaded net-plugin ABI shared by NVIDIA NCCL and AMD RCCL."""

    LIBNCCL_NET = "libnccl-net.so"
    LIBRCCL_NET = "librccl-net.so"


class NcclNetDevCommMode(enum.Enum):
    """Device-offload communicator handle negotiation across the ncclNet seam."""

    NONE = "none"
    SEND_DEV_COMM = "sendDevComm"
    RECV_DEV_COMM = "recvDevComm"
    SEND_AND_RECV_DEV_COMM = "sendDevComm+recvDevComm"

    @property
    def requests_send_dev_comm(self) -> bool:
        return self in (
            NcclNetDevCommMode.SEND_DEV_COMM,
            NcclNetDevCommMode.SEND_AND_RECV_DEV_COMM,
        )

    @property
    def requests_recv_dev_comm(self) -> bool:
        return self in (
            NcclNetDevCommMode.RECV_DEV_COMM,
            NcclNetDevCommMode.SEND_AND_RECV_DEV_COMM,
        )

    @property
    def payload_dma_source(self) -> str:
        return (
            "gpu_fifo_device_offload"
            if self.requests_send_dev_comm
            else "host_proxy_fifo"
        )


@dataclass(frozen=True)
class NcclEmissionPortTarget:
    """Device port targeted by one side of the ncclNet packet-emission seam."""

    port_id: str
    device_kind: str
    protocol: str
    mtu_bytes: int = 1024
    enabled: bool = True
    wire_header_bytes: int = 0
    link_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _string(self.port_id, "port_target.port_id")
        _string(self.device_kind, "port_target.device_kind")
        _string(self.protocol, "port_target.protocol")
        allowed_protocols = _ALLOWED_PORT_PROTOCOLS.get(self.device_kind)
        if allowed_protocols is None:
            raise ValueError(
                f"port_target.device_kind: unsupported device_kind {self.device_kind!r}; "
                f"expected one of {sorted(_ALLOWED_PORT_PROTOCOLS)}"
            )
        if self.protocol not in allowed_protocols:
            raise ValueError(
                f"port_target.protocol: protocol {self.protocol!r} is incompatible with "
                f"device_kind {self.device_kind!r}; expected one of {list(allowed_protocols)}"
            )
        _require_positive_integer("mtu_bytes", self.mtu_bytes)
        _boolean(self.enabled, "port_target.enabled")
        _integer(self.wire_header_bytes, "port_target.wire_header_bytes", nonnegative=True)
        if not isinstance(self.link_ids, (tuple, list)):
            raise TypeError("port_target.link_ids: expected a tuple or list of strings")
        normalized_links = tuple(
            _string(item, f"port_target.link_ids[{index}]")
            for index, item in enumerate(self.link_ids)
        )
        if len(set(normalized_links)) != len(normalized_links):
            raise ValueError("port_target.link_ids: duplicate physical link identity")
        object.__setattr__(self, "link_ids", normalized_links)

    @classmethod
    def from_gpu_port(
        cls,
        port: GpuPortConfig,
        *,
        mtu_bytes: int = 1024,
        wire_header_bytes: int = 0,
        link_ids: Sequence[str] = (),
    ) -> NcclEmissionPortTarget:
        """Bind an intra-node GPU peer-store emission target from GpuPortConfig."""

        if not isinstance(port, GpuPortConfig):
            raise TypeError("port must be a GpuPortConfig")
        if port.role is not GpuPortRole.PEER_LINK or port.protocol not in (
            GpuPortProtocol.NVLINK,
            GpuPortProtocol.XGMI,
            GpuPortProtocol.UALINK,
        ):
            raise ValueError(
                f"GPU port {port.port_id!r} ({port.role.value}/{port.protocol.value}) "
                "cannot carry intra-node collective peer stores; a peer-link "
                "nvlink, xgmi, or ualink port is required"
            )
        if port.direction is GpuPortDirection.INGRESS:
            raise ValueError(
                f"GPU port {port.port_id!r} is ingress-only and cannot emit peer stores"
            )
        return cls(
            port_id=port.port_id,
            device_kind="gpu",
            protocol=port.protocol.value,
            mtu_bytes=mtu_bytes,
            enabled=port.enabled,
            wire_header_bytes=wire_header_bytes,
            link_ids=tuple(link_ids),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "port_id": self.port_id,
            "device_kind": self.device_kind,
            "protocol": self.protocol,
            "mtu_bytes": self.mtu_bytes,
            "enabled": self.enabled,
            "wire_header_bytes": self.wire_header_bytes,
            "link_ids": list(self.link_ids),
        }

    @classmethod
    def from_json(cls, value: Any, path: str = "port_target") -> NcclEmissionPortTarget:
        payload = _object(value, path)
        _fields(
            payload,
            path,
            required={
                "port_id",
                "device_kind",
                "protocol",
                "mtu_bytes",
                "enabled",
                "wire_header_bytes",
                "link_ids",
            },
        )
        return cls(
            port_id=_string(payload["port_id"], f"{path}.port_id"),
            device_kind=_string(payload["device_kind"], f"{path}.device_kind"),
            protocol=_string(payload["protocol"], f"{path}.protocol"),
            mtu_bytes=_integer(payload["mtu_bytes"], f"{path}.mtu_bytes", minimum=1),
            enabled=_boolean(payload["enabled"], f"{path}.enabled"),
            wire_header_bytes=_integer(
                payload["wire_header_bytes"],
                f"{path}.wire_header_bytes",
                nonnegative=True,
            ),
            link_ids=_string_tuple(payload["link_ids"], f"{path}.link_ids"),
        )


@dataclass(frozen=True)
class NcclNetPluginSeam:
    """Opt-in ncclNet/rccl-net plugin ABI declaration and target device ports."""

    plugin_library: NcclNetPluginLibrary = NcclNetPluginLibrary.LIBNCCL_NET
    exported_symbols: tuple[str, ...] = NCCL_NET_REQUIRED_EXPORTS
    dev_comm_mode: NcclNetDevCommMode = NcclNetDevCommMode.NONE
    nic_port: NcclEmissionPortTarget | None = None
    gpu_peer_port: NcclEmissionPortTarget | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.plugin_library, NcclNetPluginLibrary):
            raise TypeError("plugin_library must be an NcclNetPluginLibrary")
        if not isinstance(self.dev_comm_mode, NcclNetDevCommMode):
            raise TypeError("dev_comm_mode must be an NcclNetDevCommMode")
        if not isinstance(self.exported_symbols, (tuple, list)):
            raise TypeError("exported_symbols must be a sequence of symbol names")
        normalized_exports = tuple(
            _string(symbol, f"exported_symbols[{index}]")
            for index, symbol in enumerate(self.exported_symbols)
        )
        if len(set(normalized_exports)) != len(normalized_exports):
            raise ValueError("exported_symbols contains duplicate symbol names")
        missing = [
            symbol for symbol in NCCL_NET_REQUIRED_EXPORTS if symbol not in normalized_exports
        ]
        if missing:
            raise ValueError(
                f"plugin {self.plugin_library.value!r} is missing required ncclNet "
                f"exports {missing}"
            )
        unknown = [
            symbol for symbol in normalized_exports if symbol not in NCCL_NET_KNOWN_EXPORTS
        ]
        if unknown:
            raise ValueError(
                f"plugin {self.plugin_library.value!r} declares unsupported ncclNet "
                f"exports {unknown}"
            )
        object.__setattr__(self, "exported_symbols", normalized_exports)
        if self.nic_port is not None:
            if not isinstance(self.nic_port, NcclEmissionPortTarget):
                raise TypeError("nic_port must be an NcclEmissionPortTarget or None")
            if self.nic_port.device_kind != "rnic":
                raise ValueError(
                    f"nic_port {self.nic_port.port_id!r} must have device_kind 'rnic', "
                    f"got {self.nic_port.device_kind!r}"
                )
        if self.gpu_peer_port is not None:
            if not isinstance(self.gpu_peer_port, NcclEmissionPortTarget):
                raise TypeError("gpu_peer_port must be an NcclEmissionPortTarget or None")
            if self.gpu_peer_port.device_kind != "gpu":
                raise ValueError(
                    f"gpu_peer_port {self.gpu_peer_port.port_id!r} must have device_kind "
                    f"'gpu', got {self.gpu_peer_port.device_kind!r}"
                )
        if (
            self.nic_port is not None
            and self.gpu_peer_port is not None
            and self.nic_port.port_id == self.gpu_peer_port.port_id
        ):
            raise ValueError(
                f"nic_port and gpu_peer_port cannot share port_id {self.nic_port.port_id!r}"
            )

    def port_for_route(self, route: NcclRoute) -> NcclEmissionPortTarget | None:
        if route is NcclRoute.INTER_NODE:
            return self.nic_port
        return self.gpu_peer_port

    def require_enabled_port(
        self,
        route: NcclRoute,
        *,
        action: str,
    ) -> NcclEmissionPortTarget:
        target = self.port_for_route(route)
        side = "nic_port" if route is NcclRoute.INTER_NODE else "gpu_peer_port"
        if target is None:
            raise ValueError(
                f"{action} on plugin {self.plugin_library.value!r} cannot emit over "
                f"route {route.value!r}: {side} is absent"
            )
        if not target.enabled:
            raise ValueError(
                f"{action} on plugin {self.plugin_library.value!r} cannot emit onto "
                f"disabled {side} {target.port_id!r}"
            )
        return target

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": NCCL_NET_PLUGIN_SEAM_SCHEMA,
            "plugin_library": self.plugin_library.value,
            "exported_symbols": list(self.exported_symbols),
            "dev_comm_mode": self.dev_comm_mode.value,
            "nic_port": None if self.nic_port is None else self.nic_port.to_json(),
            "gpu_peer_port": (
                None if self.gpu_peer_port is None else self.gpu_peer_port.to_json()
            ),
        }

    @classmethod
    def from_json(cls, value: Any) -> NcclNetPluginSeam:
        payload = _object(value, "plugin_seam")
        _fields(
            payload,
            "plugin_seam",
            required={
                "schema",
                "plugin_library",
                "exported_symbols",
                "dev_comm_mode",
                "nic_port",
                "gpu_peer_port",
            },
        )
        schema = _string(payload["schema"], "plugin_seam.schema")
        if schema != NCCL_NET_PLUGIN_SEAM_SCHEMA:
            raise ValueError(
                f"plugin_seam.schema: unsupported schema {schema!r}; "
                f"expected {NCCL_NET_PLUGIN_SEAM_SCHEMA!r}"
            )
        return cls(
            plugin_library=_enum_value(
                NcclNetPluginLibrary,
                payload["plugin_library"],
                "plugin_seam.plugin_library",
            ),
            exported_symbols=_string_tuple(
                payload["exported_symbols"],
                "plugin_seam.exported_symbols",
            ),
            dev_comm_mode=_enum_value(
                NcclNetDevCommMode,
                payload["dev_comm_mode"],
                "plugin_seam.dev_comm_mode",
            ),
            nic_port=(
                None
                if payload["nic_port"] is None
                else NcclEmissionPortTarget.from_json(
                    payload["nic_port"],
                    "plugin_seam.nic_port",
                )
            ),
            gpu_peer_port=(
                None
                if payload["gpu_peer_port"] is None
                else NcclEmissionPortTarget.from_json(
                    payload["gpu_peer_port"],
                    "plugin_seam.gpu_peer_port",
                )
            ),
        )


@dataclass(frozen=True)
class NcclPacketAttemptIdentity:
    """One segmented packet attempt emitted onto a target device port."""

    attempt_token: int
    packet_index: int
    payload_offset_bytes: int
    payload_bytes: int
    wire_bytes: int

    def __post_init__(self) -> None:
        _integer(self.attempt_token, "attempt.attempt_token", minimum=1)
        _integer(self.packet_index, "attempt.packet_index", nonnegative=True)
        _integer(
            self.payload_offset_bytes,
            "attempt.payload_offset_bytes",
            nonnegative=True,
        )
        _integer(self.payload_bytes, "attempt.payload_bytes", minimum=1)
        _integer(self.wire_bytes, "attempt.wire_bytes", minimum=1)
        if self.wire_bytes < self.payload_bytes:
            raise ValueError("attempt.wire_bytes: wire bytes are below payload bytes")

    def to_packet_attempt_event(
        self,
        *,
        extent_token: int,
        producer_id: int,
        event_kind: str,
        event_time_ps: int,
        extent_index: int = 0,
    ) -> PacketAttemptEvent:
        return PacketAttemptEvent(
            attempt_token=self.attempt_token,
            extent_token=extent_token,
            wqe_id=producer_id,
            event_kind=event_kind,
            event_time_ps=event_time_ps,
            extent_index=extent_index,
            packet_index=self.packet_index,
            transmission_attempt=0,
            payload_offset_bytes=self.payload_offset_bytes,
            payload_bytes=self.payload_bytes,
            wire_bytes=self.wire_bytes,
            packet_kind="data",
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "attempt_token": self.attempt_token,
            "packet_index": self.packet_index,
            "payload_offset_bytes": self.payload_offset_bytes,
            "payload_bytes": self.payload_bytes,
            "wire_bytes": self.wire_bytes,
        }

    @classmethod
    def from_json(cls, value: Any, path: str = "attempt") -> NcclPacketAttemptIdentity:
        payload = _object(value, path)
        _fields(
            payload,
            path,
            required={
                "attempt_token",
                "packet_index",
                "payload_offset_bytes",
                "payload_bytes",
                "wire_bytes",
            },
        )
        return cls(
            attempt_token=_integer(
                payload["attempt_token"],
                f"{path}.attempt_token",
                minimum=1,
            ),
            packet_index=_integer(
                payload["packet_index"],
                f"{path}.packet_index",
                nonnegative=True,
            ),
            payload_offset_bytes=_integer(
                payload["payload_offset_bytes"],
                f"{path}.payload_offset_bytes",
                nonnegative=True,
            ),
            payload_bytes=_integer(
                payload["payload_bytes"],
                f"{path}.payload_bytes",
                minimum=1,
            ),
            wire_bytes=_integer(
                payload["wire_bytes"],
                f"{path}.wire_bytes",
                minimum=1,
            ),
        )


@dataclass(frozen=True)
class NcclNicEmissionArtifacts:
    """NIC-facing descriptor, doorbell, and payload DMA contract for ncclNet.isend."""

    descriptor_id: str
    isend_call_sequence: int
    post_send_call_sequence: int
    doorbell_sequence: int
    payload_dma_bytes: int
    payload_dma_source: str
    dev_comm_mode: NcclNetDevCommMode
    registered_buffer_id: str | None = None

    def __post_init__(self) -> None:
        _string(self.descriptor_id, "nic_artifacts.descriptor_id")
        _integer(
            self.isend_call_sequence,
            "nic_artifacts.isend_call_sequence",
            nonnegative=True,
        )
        _integer(
            self.post_send_call_sequence,
            "nic_artifacts.post_send_call_sequence",
            nonnegative=True,
        )
        _integer(
            self.doorbell_sequence,
            "nic_artifacts.doorbell_sequence",
            nonnegative=True,
        )
        if not (
            self.isend_call_sequence
            < self.post_send_call_sequence
            < self.doorbell_sequence
        ):
            raise ValueError(
                "nic_artifacts: expected isend_call_sequence < post_send_call_sequence "
                "< doorbell_sequence"
            )
        _integer(self.payload_dma_bytes, "nic_artifacts.payload_dma_bytes", minimum=1)
        _string(self.payload_dma_source, "nic_artifacts.payload_dma_source")
        if self.payload_dma_source not in _PAYLOAD_DMA_SOURCES:
            raise ValueError(
                f"nic_artifacts.payload_dma_source: unknown DMA source "
                f"{self.payload_dma_source!r}"
            )
        if not isinstance(self.dev_comm_mode, NcclNetDevCommMode):
            raise TypeError("nic_artifacts.dev_comm_mode: expected NcclNetDevCommMode")
        if self.payload_dma_source != self.dev_comm_mode.payload_dma_source:
            raise ValueError(
                "nic_artifacts.payload_dma_source disagrees with dev_comm_mode"
            )
        _optional_string(
            self.registered_buffer_id,
            "nic_artifacts.registered_buffer_id",
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "descriptor_id": self.descriptor_id,
            "isend_call_sequence": self.isend_call_sequence,
            "post_send_call_sequence": self.post_send_call_sequence,
            "doorbell_sequence": self.doorbell_sequence,
            "payload_dma_bytes": self.payload_dma_bytes,
            "payload_dma_source": self.payload_dma_source,
            "dev_comm_mode": self.dev_comm_mode.value,
            "registered_buffer_id": self.registered_buffer_id,
        }

    @classmethod
    def from_json(cls, value: Any, path: str = "nic_artifacts") -> NcclNicEmissionArtifacts:
        payload = _object(value, path)
        _fields(
            payload,
            path,
            required={
                "descriptor_id",
                "isend_call_sequence",
                "post_send_call_sequence",
                "doorbell_sequence",
                "payload_dma_bytes",
                "payload_dma_source",
                "dev_comm_mode",
                "registered_buffer_id",
            },
        )
        return cls(
            descriptor_id=_string(payload["descriptor_id"], f"{path}.descriptor_id"),
            isend_call_sequence=_integer(
                payload["isend_call_sequence"],
                f"{path}.isend_call_sequence",
                nonnegative=True,
            ),
            post_send_call_sequence=_integer(
                payload["post_send_call_sequence"],
                f"{path}.post_send_call_sequence",
                nonnegative=True,
            ),
            doorbell_sequence=_integer(
                payload["doorbell_sequence"],
                f"{path}.doorbell_sequence",
                nonnegative=True,
            ),
            payload_dma_bytes=_integer(
                payload["payload_dma_bytes"],
                f"{path}.payload_dma_bytes",
                minimum=1,
            ),
            payload_dma_source=_string(
                payload["payload_dma_source"],
                f"{path}.payload_dma_source",
            ),
            dev_comm_mode=_enum_value(
                NcclNetDevCommMode,
                payload["dev_comm_mode"],
                f"{path}.dev_comm_mode",
            ),
            registered_buffer_id=_optional_string(
                payload["registered_buffer_id"],
                f"{path}.registered_buffer_id",
            ),
        )


@dataclass(frozen=True)
class NcclGpuPeerStoreArtifacts:
    """GPU-facing intra-node peer-store contract emitted instead of NIC WQEs."""

    peer_store_call_sequence: int
    store_count: int
    peer_store_bytes: int
    target_peer_rank: int
    transport_protocol: str

    def __post_init__(self) -> None:
        _integer(
            self.peer_store_call_sequence,
            "gpu_peer_artifacts.peer_store_call_sequence",
            nonnegative=True,
        )
        _integer(self.store_count, "gpu_peer_artifacts.store_count", minimum=1)
        _integer(
            self.peer_store_bytes,
            "gpu_peer_artifacts.peer_store_bytes",
            minimum=1,
        )
        _integer(
            self.target_peer_rank,
            "gpu_peer_artifacts.target_peer_rank",
            nonnegative=True,
        )
        _string(
            self.transport_protocol,
            "gpu_peer_artifacts.transport_protocol",
        )
        if self.transport_protocol not in _ALLOWED_PORT_PROTOCOLS["gpu"]:
            raise ValueError(
                f"gpu_peer_artifacts.transport_protocol: unsupported GPU peer "
                f"protocol {self.transport_protocol!r}"
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "peer_store_call_sequence": self.peer_store_call_sequence,
            "store_count": self.store_count,
            "peer_store_bytes": self.peer_store_bytes,
            "target_peer_rank": self.target_peer_rank,
            "transport_protocol": self.transport_protocol,
        }

    @classmethod
    def from_json(
        cls,
        value: Any,
        path: str = "gpu_peer_artifacts",
    ) -> NcclGpuPeerStoreArtifacts:
        payload = _object(value, path)
        _fields(
            payload,
            path,
            required={
                "peer_store_call_sequence",
                "store_count",
                "peer_store_bytes",
                "target_peer_rank",
                "transport_protocol",
            },
        )
        return cls(
            peer_store_call_sequence=_integer(
                payload["peer_store_call_sequence"],
                f"{path}.peer_store_call_sequence",
                nonnegative=True,
            ),
            store_count=_integer(payload["store_count"], f"{path}.store_count", minimum=1),
            peer_store_bytes=_integer(
                payload["peer_store_bytes"],
                f"{path}.peer_store_bytes",
                minimum=1,
            ),
            target_peer_rank=_integer(
                payload["target_peer_rank"],
                f"{path}.target_peer_rank",
                nonnegative=True,
            ),
            transport_protocol=_string(
                payload["transport_protocol"],
                f"{path}.transport_protocol",
            ),
        )


@dataclass(frozen=True)
class NcclNetPacketEmission:
    """One device-facing packet emission recorded at the ncclNet plugin ABI seam."""

    emission_sequence: int
    timestamp_ps: int
    communicator_id: str
    operation_id: str
    rank: int
    send_peer_rank: int
    route: NcclRoute
    plugin_library: NcclNetPluginLibrary
    channel_id: int
    chunk_id: int
    slot_id: int | None
    payload_bytes: int
    port_id: str
    device_kind: str
    port_protocol: str
    mtu_bytes: int
    extent_token: int
    producer_id: int
    attempts: tuple[NcclPacketAttemptIdentity, ...]
    nic_artifacts: NcclNicEmissionArtifacts | None = None
    gpu_peer_artifacts: NcclGpuPeerStoreArtifacts | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.attempts, tuple):
            object.__setattr__(self, "attempts", tuple(self.attempts))
        _validate_nccl_net_packet_emission(self)

    @property
    def attempt_tokens(self) -> tuple[int, ...]:
        return tuple(attempt.attempt_token for attempt in self.attempts)

    def to_json(self) -> dict[str, Any]:
        return nccl_net_packet_emission_to_json(self)

    @classmethod
    def from_json(cls, value: Any) -> NcclNetPacketEmission:
        return nccl_net_packet_emission_from_json(value)


def _validate_nccl_net_packet_emission(
    emission: NcclNetPacketEmission,
    path: str = "emission",
) -> None:
    if not isinstance(emission, NcclNetPacketEmission):
        raise TypeError(f"{path}: expected NcclNetPacketEmission")
    _integer(emission.emission_sequence, f"{path}.emission_sequence", nonnegative=True)
    _integer(emission.timestamp_ps, f"{path}.timestamp_ps", nonnegative=True)
    _string(emission.communicator_id, f"{path}.communicator_id")
    _string(emission.operation_id, f"{path}.operation_id")
    _integer(emission.rank, f"{path}.rank", nonnegative=True)
    _integer(emission.send_peer_rank, f"{path}.send_peer_rank", nonnegative=True)
    if not isinstance(emission.route, NcclRoute):
        raise TypeError(f"{path}.route: expected NcclRoute")
    if not isinstance(emission.plugin_library, NcclNetPluginLibrary):
        raise TypeError(f"{path}.plugin_library: expected NcclNetPluginLibrary")
    _integer(emission.channel_id, f"{path}.channel_id", nonnegative=True)
    _integer(emission.chunk_id, f"{path}.chunk_id", nonnegative=True)
    _optional_integer(emission.slot_id, f"{path}.slot_id", nonnegative=True)
    _integer(emission.payload_bytes, f"{path}.payload_bytes", minimum=1)
    _string(emission.port_id, f"{path}.port_id")
    _string(emission.device_kind, f"{path}.device_kind")
    _string(emission.port_protocol, f"{path}.port_protocol")
    if emission.device_kind not in _ALLOWED_PORT_PROTOCOLS:
        raise ValueError(
            f"{path}.device_kind: unsupported device_kind {emission.device_kind!r}"
        )
    if emission.port_protocol not in _ALLOWED_PORT_PROTOCOLS[emission.device_kind]:
        raise ValueError(
            f"{path}.port_protocol: protocol {emission.port_protocol!r} does not "
            f"match device_kind {emission.device_kind!r}"
        )
    _integer(emission.mtu_bytes, f"{path}.mtu_bytes", minimum=1)
    _integer(emission.extent_token, f"{path}.extent_token", minimum=1)
    _integer(emission.producer_id, f"{path}.producer_id", minimum=1)
    if not emission.attempts:
        raise ValueError(f"{path}.attempts: at least one packet attempt is required")
    expected_attempts = (emission.payload_bytes + emission.mtu_bytes - 1) // emission.mtu_bytes
    if len(emission.attempts) != expected_attempts:
        raise ValueError(
            f"{path}.attempts: expected {expected_attempts} segmented attempts, "
            f"got {len(emission.attempts)}"
        )
    cursor = 0
    seen_attempt_tokens: set[int] = set()
    for index, attempt in enumerate(emission.attempts):
        if not isinstance(attempt, NcclPacketAttemptIdentity):
            raise TypeError(f"{path}.attempts[{index}]: expected NcclPacketAttemptIdentity")
        if attempt.packet_index != index:
            raise ValueError(
                f"{path}.attempts[{index}].packet_index: expected {index}, "
                f"got {attempt.packet_index}"
            )
        if attempt.payload_offset_bytes != cursor:
            raise ValueError(
                f"{path}.attempts[{index}].payload_offset_bytes: expected {cursor}, "
                f"got {attempt.payload_offset_bytes}"
            )
        expected_slice = min(emission.mtu_bytes, emission.payload_bytes - cursor)
        if attempt.payload_bytes != expected_slice:
            raise ValueError(
                f"{path}.attempts[{index}].payload_bytes: expected {expected_slice}, "
                f"got {attempt.payload_bytes}"
            )
        if attempt.attempt_token == emission.extent_token:
            raise ValueError(f"{path}.attempts[{index}]: attempt token aliases extent token")
        if attempt.attempt_token in seen_attempt_tokens:
            raise ValueError(f"{path}.attempts[{index}]: duplicate attempt token")
        seen_attempt_tokens.add(attempt.attempt_token)
        cursor += attempt.payload_bytes
    if cursor != emission.payload_bytes:
        raise ValueError(f"{path}.attempts: segmented bytes do not sum to payload_bytes")

    if emission.route is NcclRoute.INTER_NODE:
        if emission.device_kind != "rnic":
            raise ValueError(f"{path}: inter-node emission must target an rnic port")
        if emission.slot_id is None:
            raise ValueError(f"{path}: inter-node emission requires a FIFO slot_id")
        if emission.nic_artifacts is None or emission.gpu_peer_artifacts is not None:
            raise ValueError(
                f"{path}: inter-node emission requires nic_artifacts and no gpu_peer_artifacts"
            )
        if not isinstance(emission.nic_artifacts, NcclNicEmissionArtifacts):
            raise TypeError(f"{path}.nic_artifacts: expected NcclNicEmissionArtifacts")
        if emission.nic_artifacts.payload_dma_bytes != emission.payload_bytes:
            raise ValueError(
                f"{path}.nic_artifacts.payload_dma_bytes disagrees with payload_bytes"
            )
    else:
        if emission.device_kind != "gpu":
            raise ValueError(f"{path}: intra-node emission must target a gpu port")
        if emission.slot_id is not None:
            raise ValueError(f"{path}: intra-node emission does not use a proxy FIFO slot_id")
        if emission.gpu_peer_artifacts is None or emission.nic_artifacts is not None:
            raise ValueError(
                f"{path}: intra-node emission requires gpu_peer_artifacts and no nic_artifacts"
            )
        if not isinstance(emission.gpu_peer_artifacts, NcclGpuPeerStoreArtifacts):
            raise TypeError(
                f"{path}.gpu_peer_artifacts: expected NcclGpuPeerStoreArtifacts"
            )
        if emission.gpu_peer_artifacts.peer_store_bytes != emission.payload_bytes:
            raise ValueError(
                f"{path}.gpu_peer_artifacts.peer_store_bytes disagrees with payload_bytes"
            )
        if emission.gpu_peer_artifacts.store_count != len(emission.attempts):
            raise ValueError(
                f"{path}.gpu_peer_artifacts.store_count disagrees with attempt count"
            )
        if emission.gpu_peer_artifacts.target_peer_rank != emission.send_peer_rank:
            raise ValueError(
                f"{path}.gpu_peer_artifacts.target_peer_rank disagrees with send_peer_rank"
            )
        if emission.gpu_peer_artifacts.transport_protocol != emission.port_protocol:
            raise ValueError(
                f"{path}.gpu_peer_artifacts.transport_protocol disagrees with port_protocol"
            )


_EMISSION_FIELDS = {
    "schema",
    "emission_sequence",
    "timestamp_ps",
    "communicator_id",
    "operation_id",
    "rank",
    "send_peer_rank",
    "route",
    "plugin_library",
    "channel_id",
    "chunk_id",
    "slot_id",
    "payload_bytes",
    "port_id",
    "device_kind",
    "port_protocol",
    "mtu_bytes",
    "extent_token",
    "producer_id",
    "attempts",
    "nic_artifacts",
    "gpu_peer_artifacts",
}


def nccl_net_packet_emission_to_json(emission: NcclNetPacketEmission) -> dict[str, Any]:
    """Serialize one device packet emission with its strict schema tag."""

    _validate_nccl_net_packet_emission(emission)
    return {
        "schema": NCCL_NET_PACKET_EMISSION_SCHEMA,
        "emission_sequence": emission.emission_sequence,
        "timestamp_ps": emission.timestamp_ps,
        "communicator_id": emission.communicator_id,
        "operation_id": emission.operation_id,
        "rank": emission.rank,
        "send_peer_rank": emission.send_peer_rank,
        "route": emission.route.value,
        "plugin_library": emission.plugin_library.value,
        "channel_id": emission.channel_id,
        "chunk_id": emission.chunk_id,
        "slot_id": emission.slot_id,
        "payload_bytes": emission.payload_bytes,
        "port_id": emission.port_id,
        "device_kind": emission.device_kind,
        "port_protocol": emission.port_protocol,
        "mtu_bytes": emission.mtu_bytes,
        "extent_token": emission.extent_token,
        "producer_id": emission.producer_id,
        "attempts": [attempt.to_json() for attempt in emission.attempts],
        "nic_artifacts": (
            None if emission.nic_artifacts is None else emission.nic_artifacts.to_json()
        ),
        "gpu_peer_artifacts": (
            None
            if emission.gpu_peer_artifacts is None
            else emission.gpu_peer_artifacts.to_json()
        ),
    }


def nccl_net_packet_emission_from_json(value: Any) -> NcclNetPacketEmission:
    """Parse one strict simllm-nccl-net-packet-emission-v1 object."""

    payload = _object(value, "emission")
    _fields(payload, "emission", required=_EMISSION_FIELDS)
    schema = _string(payload["schema"], "emission.schema")
    if schema != NCCL_NET_PACKET_EMISSION_SCHEMA:
        raise ValueError(
            f"emission.schema: unsupported schema {schema!r}; "
            f"expected {NCCL_NET_PACKET_EMISSION_SCHEMA!r}"
        )
    attempts = tuple(
        NcclPacketAttemptIdentity.from_json(item, f"emission.attempts[{index}]")
        for index, item in enumerate(_array(payload["attempts"], "emission.attempts"))
    )
    return NcclNetPacketEmission(
        emission_sequence=_integer(
            payload["emission_sequence"],
            "emission.emission_sequence",
            nonnegative=True,
        ),
        timestamp_ps=_integer(
            payload["timestamp_ps"],
            "emission.timestamp_ps",
            nonnegative=True,
        ),
        communicator_id=_string(
            payload["communicator_id"],
            "emission.communicator_id",
        ),
        operation_id=_string(payload["operation_id"], "emission.operation_id"),
        rank=_integer(payload["rank"], "emission.rank", nonnegative=True),
        send_peer_rank=_integer(
            payload["send_peer_rank"],
            "emission.send_peer_rank",
            nonnegative=True,
        ),
        route=_enum_value(NcclRoute, payload["route"], "emission.route"),
        plugin_library=_enum_value(
            NcclNetPluginLibrary,
            payload["plugin_library"],
            "emission.plugin_library",
        ),
        channel_id=_integer(
            payload["channel_id"],
            "emission.channel_id",
            nonnegative=True,
        ),
        chunk_id=_integer(payload["chunk_id"], "emission.chunk_id", nonnegative=True),
        slot_id=_optional_integer(payload["slot_id"], "emission.slot_id", nonnegative=True),
        payload_bytes=_integer(
            payload["payload_bytes"],
            "emission.payload_bytes",
            minimum=1,
        ),
        port_id=_string(payload["port_id"], "emission.port_id"),
        device_kind=_string(payload["device_kind"], "emission.device_kind"),
        port_protocol=_string(payload["port_protocol"], "emission.port_protocol"),
        mtu_bytes=_integer(payload["mtu_bytes"], "emission.mtu_bytes", minimum=1),
        extent_token=_integer(payload["extent_token"], "emission.extent_token", minimum=1),
        producer_id=_integer(payload["producer_id"], "emission.producer_id", minimum=1),
        attempts=attempts,
        nic_artifacts=(
            None
            if payload["nic_artifacts"] is None
            else NcclNicEmissionArtifacts.from_json(
                payload["nic_artifacts"],
                "emission.nic_artifacts",
            )
        ),
        gpu_peer_artifacts=(
            None
            if payload["gpu_peer_artifacts"] is None
            else NcclGpuPeerStoreArtifacts.from_json(
                payload["gpu_peer_artifacts"],
                "emission.gpu_peer_artifacts",
            )
        ),
    )


def validate_nccl_net_packet_emissions(
    emissions: Sequence[NcclNetPacketEmission],
    *,
    stack_events: Sequence[NcclStackEvent] | None = None,
) -> dict[str, PacketPortLedger]:
    """Validate emission ordering, per-port PacketPortLedger conservation, and stack links."""

    if stack_events is not None:
        validate_nccl_stack_events(stack_events)
    previous_timestamp = -1
    ledgers: dict[str, PacketPortLedger] = {}
    port_signatures: dict[str, tuple[str, str]] = {}
    last_extent_by_port: dict[str, int] = {}
    last_attempt_by_port: dict[str, int] = {}
    extent_tokens_by_port: dict[str, set[int]] = {}
    attempt_tokens_by_port: dict[str, set[int]] = {}

    for expected_seq, emission in enumerate(emissions):
        path = f"emissions[{expected_seq}]"
        _validate_nccl_net_packet_emission(emission, path)
        if emission.emission_sequence != expected_seq:
            raise ValueError(
                f"{path}.emission_sequence: expected {expected_seq}, "
                f"got {emission.emission_sequence}"
            )
        if emission.timestamp_ps < previous_timestamp:
            raise ValueError(f"{path}.timestamp_ps: emission time moved backward")
        previous_timestamp = emission.timestamp_ps

        signature = (emission.device_kind, emission.port_protocol)
        existing_sig = port_signatures.get(emission.port_id)
        if existing_sig is None:
            port_signatures[emission.port_id] = signature
            ledgers[emission.port_id] = PacketPortLedger(
                PacketPortContext(
                    session_id=f"nccl-net-seam:{emission.port_id}",
                    port_id=emission.port_id,
                )
            )
            extent_tokens_by_port[emission.port_id] = set()
            attempt_tokens_by_port[emission.port_id] = set()
        elif existing_sig != signature:
            raise ValueError(
                f"{path}.port_id: port {emission.port_id!r} changed signature "
                f"from {existing_sig} to {signature}"
            )

        prev_extent = last_extent_by_port.get(emission.port_id, 0)
        if emission.extent_token <= prev_extent:
            raise ValueError(
                f"{path}.extent_token: non-monotonic extent_token {emission.extent_token} "
                f"on port {emission.port_id!r}"
            )
        if emission.extent_token in attempt_tokens_by_port[emission.port_id]:
            raise ValueError(
                f"{path}.extent_token: extent_token {emission.extent_token} collides "
                f"with an attempt token on port {emission.port_id!r}"
            )
        last_extent_by_port[emission.port_id] = emission.extent_token
        extent_tokens_by_port[emission.port_id].add(emission.extent_token)

        ledger = ledgers[emission.port_id]
        ledger.admit(
            PacketExtentAdmission(
                extent_token=emission.extent_token,
                producer_id=emission.producer_id,
                payload_bytes=emission.payload_bytes,
                eligible_at_ps=emission.timestamp_ps,
            )
        )
        prev_attempt = last_attempt_by_port.get(emission.port_id, 0)
        for attempt in emission.attempts:
            if attempt.attempt_token <= prev_attempt:
                raise ValueError(
                    f"{path}.attempts[{attempt.packet_index}].attempt_token: "
                    f"non-monotonic attempt_token {attempt.attempt_token}"
                )
            if attempt.attempt_token in extent_tokens_by_port[emission.port_id]:
                raise ValueError(
                    f"{path}.attempts[{attempt.packet_index}].attempt_token: "
                    f"attempt_token {attempt.attempt_token} collides with an extent token"
                )
            prev_attempt = attempt.attempt_token
            attempt_tokens_by_port[emission.port_id].add(attempt.attempt_token)
            for event_kind in (
                "packet_tx_started",
                "packet_tx_finished",
                "packet_rx_arrived",
                "delivered",
            ):
                ledger.observe(
                    attempt.to_packet_attempt_event(
                        extent_token=emission.extent_token,
                        producer_id=emission.producer_id,
                        event_kind=event_kind,
                        event_time_ps=emission.timestamp_ps,
                    )
                )
        last_attempt_by_port[emission.port_id] = prev_attempt
        ledger.retire(
            PacketExtentTerminal(
                extent_token=emission.extent_token,
                producer_id=emission.producer_id,
                kind="delivered",
                at_ps=emission.timestamp_ps,
            )
        )

        if stack_events is not None:
            _validate_emission_against_stack_events(emission, stack_events, path)

    for ledger in ledgers.values():
        ledger.snapshot(final=True)
    return ledgers


def _validate_emission_against_stack_events(
    emission: NcclNetPacketEmission,
    stack_events: Sequence[NcclStackEvent],
    path: str,
) -> None:
    def _event_at(seq: int, expected_fn: str) -> NcclStackEvent:
        if seq < 0 or seq >= len(stack_events):
            raise ValueError(
                f"{path}: referenced event sequence {seq} for {expected_fn!r} is out of range"
            )
        ev = stack_events[seq]
        if ev.function != expected_fn:
            raise ValueError(
                f"{path}: event[{seq}] has function {ev.function!r}, expected {expected_fn!r}"
            )
        if (
            ev.communicator_id != emission.communicator_id
            or ev.operation_id != emission.operation_id
            or ev.rank != emission.rank
            or ev.channel_id != emission.channel_id
            or ev.chunk_id != emission.chunk_id
            or ev.send_peer_rank != emission.send_peer_rank
        ):
            raise ValueError(
                f"{path}: event[{seq}] ({expected_fn}) metadata disagrees with emission"
            )
        return ev

    if emission.route is NcclRoute.INTER_NODE:
        assert emission.nic_artifacts is not None
        isend_ev = _event_at(emission.nic_artifacts.isend_call_sequence, "ncclNet.isend")
        post_ev = _event_at(
            emission.nic_artifacts.post_send_call_sequence,
            "wrap_ibv_post_send",
        )
        db_ev = _event_at(
            emission.nic_artifacts.doorbell_sequence,
            "simllmRnicRingDoorbell",
        )
        if (
            isend_ev.slot_id != emission.slot_id
            or post_ev.slot_id != emission.slot_id
            or db_ev.slot_id != emission.slot_id
            or isend_ev.value != emission.payload_bytes
            or post_ev.value != emission.payload_bytes
            or db_ev.subject != "doorbell"
        ):
            raise ValueError(f"{path}: NIC event slot or payload disagrees with emission")
    else:
        assert emission.gpu_peer_artifacts is not None
        peer_ev = _event_at(
            emission.gpu_peer_artifacts.peer_store_call_sequence,
            "genericOp",
        )
        if peer_ev.subject != "nvlink" or peer_ev.value != emission.payload_bytes:
            raise ValueError(
                f"{path}: intra-node genericOp subject or byte count disagrees with emission"
            )


def nccl_net_packet_emissions_to_json(
    emissions: Sequence[NcclNetPacketEmission],
) -> list[dict[str, Any]]:
    """Serialize a complete validated device packet-emission stream."""

    validate_nccl_net_packet_emissions(emissions)
    return [nccl_net_packet_emission_to_json(item) for item in emissions]


def nccl_net_packet_emissions_from_json(
    value: Any,
) -> tuple[NcclNetPacketEmission, ...]:
    """Parse and validate a complete device packet-emission stream."""

    emissions = tuple(
        nccl_net_packet_emission_from_json(item)
        for item in _array(value, "emissions")
    )
    validate_nccl_net_packet_emissions(emissions)
    return emissions


class _NcclPortEmissionState:
    """Per-port token issuer and PacketPortLedger authority on one NcclStack."""

    def __init__(self, target: NcclEmissionPortTarget):
        self.port_id = target.port_id
        self.device_kind = target.device_kind
        self.protocol = target.protocol
        self.ledger = PacketPortLedger(
            PacketPortContext(
                session_id=f"nccl-stack:{target.port_id}",
                port_id=target.port_id,
                link_ids=target.link_ids,
                packet_kinds=("data", "other_control"),
            )
        )
        self._next_token = 1

    def check_compatible(self, target: NcclEmissionPortTarget) -> None:
        if (target.device_kind, target.protocol) != (self.device_kind, self.protocol):
            raise ValueError(
                f"port {self.port_id!r} was already bound as "
                f"({self.device_kind}, {self.protocol}), cannot rebind as "
                f"({target.device_kind}, {target.protocol})"
            )

    def admit_and_segment(
        self,
        *,
        target: NcclEmissionPortTarget,
        payload_bytes: int,
        timestamp_ps: int,
    ) -> tuple[int, int, tuple[NcclPacketAttemptIdentity, ...]]:
        self.check_compatible(target)
        extent_token = self._next_token
        producer_id = extent_token
        next_token = self._next_token + 1
        attempts: list[NcclPacketAttemptIdentity] = []
        offset = 0
        packet_index = 0
        while offset < payload_bytes:
            piece = min(target.mtu_bytes, payload_bytes - offset)
            attempts.append(
                NcclPacketAttemptIdentity(
                    attempt_token=next_token,
                    packet_index=packet_index,
                    payload_offset_bytes=offset,
                    payload_bytes=piece,
                    wire_bytes=piece + target.wire_header_bytes,
                )
            )
            next_token += 1
            offset += piece
            packet_index += 1
        self.ledger.admit(
            PacketExtentAdmission(
                extent_token=extent_token,
                producer_id=producer_id,
                payload_bytes=payload_bytes,
                eligible_at_ps=timestamp_ps,
            )
        )
        for attempt in attempts:
            for event_kind in (
                "packet_tx_started",
                "packet_tx_finished",
                "packet_rx_arrived",
                "delivered",
            ):
                self.ledger.observe(
                    attempt.to_packet_attempt_event(
                        extent_token=extent_token,
                        producer_id=producer_id,
                        event_kind=event_kind,
                        event_time_ps=timestamp_ps,
                    )
                )
        self.ledger.retire(
            PacketExtentTerminal(
                extent_token=extent_token,
                producer_id=producer_id,
                kind="delivered",
                at_ps=timestamp_ps,
            )
        )
        self._next_token = next_token
        return extent_token, producer_id, tuple(attempts)


class _NcclStackObserver:
    """The sole event sequence and timestamp issuer for one stack."""

    def __init__(self, clock: VirtualClock):
        self._clock = clock
        self._events: list[NcclStackEvent] = []

    @property
    def events(self) -> tuple[NcclStackEvent, ...]:
        return tuple(self._events)

    def call(
        self,
        function: str,
        lane: NcclStackLane,
        *,
        rank: int,
        communicator_id: str,
        operation_id: str | None = None,
        channel_id: int | None = None,
        chunk_id: int | None = None,
        slot_id: int | None = None,
        send_peer_rank: int | None = None,
        receive_peer_rank: int | None = None,
        subject: str | None = None,
        value: int | None = None,
    ) -> NcclStackEvent:
        return self._emit(
            kind=NcclStackEventKind.CALL,
            lane=lane,
            function=function,
            rank=rank,
            communicator_id=communicator_id,
            operation_id=operation_id,
            channel_id=channel_id,
            chunk_id=chunk_id,
            slot_id=slot_id,
            send_peer_rank=send_peer_rank,
            receive_peer_rank=receive_peer_rank,
            subject=subject,
            value=value,
        )

    def signal(
        self,
        function: str,
        lane: NcclStackLane,
        *,
        rank: int,
        communicator_id: str,
        operation_id: str,
        subject: str,
        value: int,
        channel_id: int | None = None,
        chunk_id: int | None = None,
        slot_id: int | None = None,
        send_peer_rank: int | None = None,
        receive_peer_rank: int | None = None,
    ) -> NcclStackEvent:
        return self._emit(
            kind=NcclStackEventKind.SIGNAL_STORE,
            lane=lane,
            function=function,
            rank=rank,
            communicator_id=communicator_id,
            operation_id=operation_id,
            channel_id=channel_id,
            chunk_id=chunk_id,
            slot_id=slot_id,
            send_peer_rank=send_peer_rank,
            receive_peer_rank=receive_peer_rank,
            subject=subject,
            value=value,
        )

    def poll(
        self,
        function: str,
        lane: NcclStackLane,
        producer: NcclStackEvent,
        *,
        chunk_id: int | None = None,
    ) -> NcclStackEvent:
        sequence = producer.sequence
        if sequence >= len(self._events) or self._events[sequence] is not producer:
            raise ValueError("a poll producer must belong to this stack observer")
        if producer.kind is not NcclStackEventKind.SIGNAL_STORE:
            raise ValueError("a poll producer must be a signal-store event")
        observed_chunk = producer.chunk_id if chunk_id is None else chunk_id
        event = self._make_event(
            kind=NcclStackEventKind.POLL_OBSERVES,
            lane=lane,
            function=function,
            rank=producer.rank,
            communicator_id=producer.communicator_id,
            operation_id=producer.operation_id,
            channel_id=producer.channel_id,
            chunk_id=observed_chunk,
            slot_id=producer.slot_id,
            send_peer_rank=producer.send_peer_rank,
            receive_peer_rank=producer.receive_peer_rank,
            subject=producer.subject,
            value=producer.value,
            observed_signal_sequence=producer.sequence,
        )
        mismatched = _poll_identity_mismatches(event, producer)
        if mismatched:
            raise ValueError(f"poll and producer disagree on {mismatched}")
        self._events.append(event)
        return event

    def _make_event(
        self,
        *,
        kind: NcclStackEventKind,
        lane: NcclStackLane,
        function: str,
        rank: int,
        communicator_id: str,
        operation_id: str | None,
        channel_id: int | None,
        chunk_id: int | None,
        slot_id: int | None,
        send_peer_rank: int | None,
        receive_peer_rank: int | None,
        subject: str | None,
        value: int | None,
        observed_signal_sequence: int | None = None,
    ) -> NcclStackEvent:
        timestamp_ps = _integer(self._clock.now_ps, "clock.now_ps", nonnegative=True)
        if self._events and timestamp_ps < self._events[-1].timestamp_ps:
            raise ValueError("the caller-supplied virtual clock moved backward")
        return NcclStackEvent(
            sequence=len(self._events),
            timestamp_ps=timestamp_ps,
            kind=kind,
            lane=lane,
            function=function,
            rank=rank,
            communicator_id=communicator_id,
            operation_id=operation_id,
            channel_id=channel_id,
            chunk_id=chunk_id,
            slot_id=slot_id,
            send_peer_rank=send_peer_rank,
            receive_peer_rank=receive_peer_rank,
            subject=subject,
            value=value,
            observed_signal_sequence=observed_signal_sequence,
        )

    def _emit(self, **fields: Any) -> NcclStackEvent:
        event = self._make_event(**fields)
        self._events.append(event)
        return event


def _require_positive_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_nonnegative_payload_bytes(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("payload_bytes must be an integer")
    if value < 0:
        raise ValueError("payload_bytes must be nonnegative")
    return value


def _require_member_rank(name: str, value: object, world_size: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value < world_size:
        raise ValueError(f"{name} must be an integer in [0, {world_size})")
    return value


@dataclass(frozen=True)
class NcclStackConfig:
    """Structural ring, GPU-lane, and FIFO settings."""

    channel_count: int = 1
    chunk_bytes: int = 1 << 20
    fifo_slots_per_channel: int = 1
    warps_per_channel: int = 1

    def __post_init__(self) -> None:
        _require_positive_integer("channel_count", self.channel_count)
        _require_positive_integer("chunk_bytes", self.chunk_bytes)
        _require_positive_integer("fifo_slots_per_channel", self.fifo_slots_per_channel)
        _require_positive_integer("warps_per_channel", self.warps_per_channel)


@dataclass(frozen=True)
class _RingLayout:
    payload_bytes: int
    wire_bytes: int
    step_count: int
    step_bytes: int
    lane_bytes: int
    chunks_per_lane_per_step: int
    total_chunks: int


def _validated_ring_layout(
    *,
    payload_bytes: object,
    world_size: int,
    config: NcclStackConfig,
) -> _RingLayout:
    payload = _require_positive_integer("payload_bytes", payload_bytes)
    lanes = world_size * config.channel_count * config.warps_per_channel
    lane_bytes, lane_remainder = divmod(payload, lanes)
    if lane_remainder:
        raise ValueError(
            "payload_bytes must divide evenly over world_size * channel_count * "
            f"warps_per_channel; {payload} bytes over {lanes} shares leaves "
            f"{lane_remainder}"
        )
    chunks_per_lane, chunk_remainder = divmod(lane_bytes, config.chunk_bytes)
    if chunk_remainder:
        raise ValueError(
            "per-warp step bytes must divide evenly into chunk_bytes; "
            f"{lane_bytes} bytes into {config.chunk_bytes}-byte chunks leaves "
            f"{chunk_remainder}"
        )
    if chunks_per_lane == 0:
        raise ValueError("chunk_bytes exceeds the per-warp step share")
    step_count = 2 * (world_size - 1)
    total_chunks = (
        step_count
        * config.channel_count
        * config.warps_per_channel
        * chunks_per_lane
    )
    return _RingLayout(
        payload_bytes=payload,
        wire_bytes=nccl_ring_egress_bytes(
            payload_bytes=payload,
            world_size=world_size,
        ),
        step_count=step_count,
        step_bytes=payload // world_size,
        lane_bytes=lane_bytes,
        chunks_per_lane_per_step=chunks_per_lane,
        total_chunks=total_chunks,
    )


@dataclass(frozen=True)
class _NcclLogicalChannel:
    channel_id: int
    send_peer: int
    receive_peer: int


@dataclass(frozen=True)
class _NcclChunk:
    chunk_id: int
    ring_step: int
    phase: str
    channel_id: int
    warp_id: int
    lane_chunk_index: int
    offset_bytes: int
    byte_count: int


@dataclass(frozen=True)
class _NcclCollectivePlan:
    payload_bytes: int
    wire_bytes: int
    step_count: int
    step_bytes: int
    lane_bytes: int
    chunk_bytes: int
    channel_count: int
    warps_per_channel: int
    chunks: tuple[_NcclChunk, ...]

    def chunks_per_channel(self) -> tuple[int, ...]:
        counts = [0] * self.channel_count
        for chunk in self.chunks:
            counts[chunk.channel_id] += 1
        return tuple(counts)

    def chunks_per_step(self) -> tuple[int, ...]:
        counts = [0] * self.step_count
        for chunk in self.chunks:
            counts[chunk.ring_step] += 1
        return tuple(counts)


class _NcclTrafficPlanner:
    def __init__(self, config: NcclStackConfig, observer: _NcclStackObserver):
        self._config = config
        self._observer = observer

    def build_rings(
        self,
        *,
        rank: int,
        world_size: int,
        communicator_id: str,
    ) -> tuple[_NcclLogicalChannel, ...]:
        send_peer = (rank + 1) % world_size
        receive_peer = (rank - 1) % world_size
        self._observer.call(
            "ncclBuildRings",
            NcclStackLane.CPU,
            rank=rank,
            communicator_id=communicator_id,
            value=self._config.channel_count,
        )
        channels = []
        for channel_id in range(self._config.channel_count):
            self._observer.call(
                "initChannel",
                NcclStackLane.CPU,
                rank=rank,
                communicator_id=communicator_id,
                channel_id=channel_id,
                send_peer_rank=send_peer,
                receive_peer_rank=receive_peer,
                subject="logical_channel",
            )
            channels.append(_NcclLogicalChannel(channel_id, send_peer, receive_peer))
        return tuple(channels)

    def plan_all_reduce(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        layout: _RingLayout,
    ) -> _NcclCollectivePlan:
        chunks = self._construct_chunks(communicator.world_size, layout)
        self._observer.call(
            "ncclEnqueueCheck",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            value=layout.payload_bytes,
        )
        self._observer.call(
            "scheduleCollTasksToPlan",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            value=layout.step_count,
        )
        self._observer.call(
            "calcCollChunking",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            value=len(chunks),
        )
        return _NcclCollectivePlan(
            payload_bytes=layout.payload_bytes,
            wire_bytes=layout.wire_bytes,
            step_count=layout.step_count,
            step_bytes=layout.step_bytes,
            lane_bytes=layout.lane_bytes,
            chunk_bytes=self._config.chunk_bytes,
            channel_count=self._config.channel_count,
            warps_per_channel=self._config.warps_per_channel,
            chunks=chunks,
        )

    def _construct_chunks(
        self,
        world_size: int,
        layout: _RingLayout,
    ) -> tuple[_NcclChunk, ...]:
        chunks = []
        chunk_id = 0
        for ring_step in range(layout.step_count):
            phase = "reduce_scatter" if ring_step < world_size - 1 else "all_gather"
            for channel_id in range(self._config.channel_count):
                for warp_id in range(self._config.warps_per_channel):
                    for lane_chunk_index in range(layout.chunks_per_lane_per_step):
                        chunks.append(
                            _NcclChunk(
                                chunk_id=chunk_id,
                                ring_step=ring_step,
                                phase=phase,
                                channel_id=channel_id,
                                warp_id=warp_id,
                                lane_chunk_index=lane_chunk_index,
                                offset_bytes=chunk_id * self._config.chunk_bytes,
                                byte_count=self._config.chunk_bytes,
                            )
                        )
                        chunk_id += 1
        if chunk_id != layout.total_chunks:
            raise RuntimeError("ring planner chunk count disagrees with validated layout")
        return tuple(chunks)

    def _construct_flexible_chunks(
        self,
        *,
        step_count: int,
        step_bytes: int,
        phase: str,
    ) -> tuple[tuple[_NcclChunk, ...], int]:
        if step_count == 0 or step_bytes == 0:
            return (), 0
        total_lanes = self._config.channel_count * self._config.warps_per_channel
        base_lane_bytes, rem_lanes = divmod(step_bytes, total_lanes)
        max_lane_bytes = base_lane_bytes + (1 if rem_lanes else 0)
        chunks: list[_NcclChunk] = []
        chunk_id = 0
        offset_bytes = 0
        for ring_step in range(step_count):
            lane_index = 0
            for channel_id in range(self._config.channel_count):
                for warp_id in range(self._config.warps_per_channel):
                    share = base_lane_bytes + (1 if lane_index < rem_lanes else 0)
                    lane_index += 1
                    consumed = 0
                    lane_chunk_index = 0
                    while consumed < share:
                        piece = min(self._config.chunk_bytes, share - consumed)
                        chunks.append(
                            _NcclChunk(
                                chunk_id=chunk_id,
                                ring_step=ring_step,
                                phase=phase,
                                channel_id=channel_id,
                                warp_id=warp_id,
                                lane_chunk_index=lane_chunk_index,
                                offset_bytes=offset_bytes,
                                byte_count=piece,
                            )
                        )
                        offset_bytes += piece
                        consumed += piece
                        chunk_id += 1
                        lane_chunk_index += 1
        if offset_bytes != step_count * step_bytes:
            raise RuntimeError("flexible planner chunk bytes disagree with step total")
        return tuple(chunks), max_lane_bytes

    def plan_flexible_collective(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        payload_bytes: int,
        step_count: int,
        step_bytes: int,
        wire_bytes: int,
        phase: str,
        is_p2p: bool,
        send_peer_rank: int | None,
        receive_peer_rank: int | None,
    ) -> _NcclCollectivePlan:
        chunks, lane_bytes = self._construct_flexible_chunks(
            step_count=step_count,
            step_bytes=step_bytes,
            phase=phase,
        )
        self._observer.call(
            "ncclEnqueueCheck",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            send_peer_rank=send_peer_rank,
            receive_peer_rank=receive_peer_rank,
            value=payload_bytes,
        )
        self._observer.call(
            "scheduleP2pTasksToPlan" if is_p2p else "scheduleCollTasksToPlan",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            send_peer_rank=send_peer_rank,
            receive_peer_rank=receive_peer_rank,
            value=step_count,
        )
        self._observer.call(
            "calcP2pChunking" if is_p2p else "calcCollChunking",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            send_peer_rank=send_peer_rank,
            receive_peer_rank=receive_peer_rank,
            value=len(chunks),
        )
        return _NcclCollectivePlan(
            payload_bytes=payload_bytes,
            wire_bytes=wire_bytes,
            step_count=step_count,
            step_bytes=step_bytes,
            lane_bytes=lane_bytes,
            chunk_bytes=self._config.chunk_bytes,
            channel_count=self._config.channel_count,
            warps_per_channel=self._config.warps_per_channel,
            chunks=chunks,
        )


@dataclass
class _NcclDataFifoSlot:
    slot_id: int
    chunk_id: int | None = None
    byte_count: int = 0
    ready: bool = False
    head_signal: NcclStackEvent | None = None


@dataclass(frozen=True)
class _NcclChannelSnapshot:
    channel_id: int
    head: int
    tail: int
    high_watermark: int
    ready_flags: tuple[bool, ...]
    slot_chunk_ids: tuple[int | None, ...]
    slot_byte_counts: tuple[int, ...]


@dataclass(frozen=True)
class _PublishedChunk:
    chunk: _NcclChunk
    slot_id: int
    ready_signal: NcclStackEvent
    tail_signal: NcclStackEvent


class _NcclGpuChannel:
    """Mutable authority for one send connector and its FIFO slots."""

    def __init__(
        self,
        logical_channel: _NcclLogicalChannel,
        fifo_slots: int,
        observer: _NcclStackObserver,
    ):
        self.logical_channel = logical_channel
        self.head = 0
        self.tail = 0
        self.high_watermark = 0
        self.slots = [_NcclDataFifoSlot(index) for index in range(fifo_slots)]
        self._observer = observer

    @property
    def has_credit(self) -> bool:
        return self.tail - self.head < len(self.slots)

    def publish(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        chunk: _NcclChunk,
    ) -> _PublishedChunk:
        if chunk.channel_id != self.logical_channel.channel_id:
            raise ValueError("chunk assigned to the wrong GPU channel")
        if not self.has_credit:
            raise RuntimeError("NCCL send FIFO is full")
        slot = self.slots[self.tail % len(self.slots)]
        if slot.ready:
            raise RuntimeError("NCCL send FIFO slot is still ready")
        if self.tail >= len(self.slots):
            if slot.head_signal is None:
                raise RuntimeError("reused NCCL send FIFO slot has no head credit")
            if slot.head_signal.sequence >= communicator._active_op_start_seq:
                self._observer.poll(
                    "waitPeer",
                    NcclStackLane.GPU,
                    slot.head_signal,
                    chunk_id=chunk.chunk_id,
                )
        slot.chunk_id = chunk.chunk_id
        slot.byte_count = chunk.byte_count
        slot.ready = True
        ready_signal = self._observer.signal(
            "waitPeer",
            NcclStackLane.GPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            channel_id=chunk.channel_id,
            chunk_id=chunk.chunk_id,
            slot_id=slot.slot_id,
            send_peer_rank=self.logical_channel.send_peer,
            subject="ready_flag",
            value=1,
        )
        self._observer.call(
            "genericOp",
            NcclStackLane.GPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            channel_id=chunk.channel_id,
            chunk_id=chunk.chunk_id,
            slot_id=slot.slot_id,
            send_peer_rank=self.logical_channel.send_peer,
            subject="data_fifo_slot",
            value=chunk.byte_count,
        )
        self.tail += 1
        self.high_watermark = max(self.high_watermark, self.tail - self.head)
        tail_signal = self._observer.signal(
            "postPeer",
            NcclStackLane.GPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            channel_id=chunk.channel_id,
            chunk_id=chunk.chunk_id,
            slot_id=slot.slot_id,
            send_peer_rank=self.logical_channel.send_peer,
            subject="tail_counter",
            value=self.tail,
        )
        return _PublishedChunk(chunk, slot.slot_id, ready_signal, tail_signal)

    def complete(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        published: _PublishedChunk,
    ) -> None:
        slot = self.slots[published.slot_id]
        if not slot.ready or slot.chunk_id != published.chunk.chunk_id:
            raise RuntimeError("proxy completion does not match the ready FIFO slot")
        if self.head >= self.tail:
            raise RuntimeError("send connector head cannot advance beyond tail")
        slot.ready = False
        slot.chunk_id = None
        slot.byte_count = 0
        self._observer.signal(
            "sendProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            channel_id=published.chunk.channel_id,
            chunk_id=published.chunk.chunk_id,
            slot_id=published.slot_id,
            send_peer_rank=self.logical_channel.send_peer,
            subject="ready_flag",
            value=0,
        )
        self.head += 1
        slot.head_signal = self._observer.signal(
            "sendProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            channel_id=published.chunk.channel_id,
            chunk_id=published.chunk.chunk_id,
            slot_id=published.slot_id,
            send_peer_rank=self.logical_channel.send_peer,
            subject="head_counter",
            value=self.head,
        )

    def snapshot(self) -> _NcclChannelSnapshot:
        return _NcclChannelSnapshot(
            channel_id=self.logical_channel.channel_id,
            head=self.head,
            tail=self.tail,
            high_watermark=self.high_watermark,
            ready_flags=tuple(slot.ready for slot in self.slots),
            slot_chunk_ids=tuple(slot.chunk_id for slot in self.slots),
            slot_byte_counts=tuple(slot.byte_count for slot in self.slots),
        )


@dataclass
class _IbverbsRequest:
    request_id: str
    communicator: _NcclCommunicator
    operation_id: str
    published: _PublishedChunk
    send_peer_rank: int
    post_send_call: NcclStackEvent
    doorbell_signal: NcclStackEvent
    completion_signal: NcclStackEvent | None = None
    polled: bool = False


class _NetworkCompletionSource:
    """Fake external completion source for the deliberate zero-time slice."""

    def __init__(self, observer: _NcclStackObserver):
        self._observer = observer
        self._posted: dict[str, _IbverbsRequest] = {}

    def register(self, request: _IbverbsRequest) -> None:
        if request.request_id in self._posted:
            raise RuntimeError(f"duplicate verbs request {request.request_id!r}")
        self._posted[request.request_id] = request

    def complete(self, request: _IbverbsRequest) -> NcclStackEvent:
        if self._posted.get(request.request_id) is not request:
            raise RuntimeError("network completion does not match a posted request")
        if request.completion_signal is not None:
            raise RuntimeError(f"verbs request {request.request_id!r} already completed")
        chunk = request.published.chunk
        signal = self._observer.signal(
            "simllmNetworkComplete",
            NcclStackLane.RNIC,
            rank=request.communicator.rank,
            communicator_id=request.communicator.communicator_id,
            operation_id=request.operation_id,
            channel_id=chunk.channel_id,
            chunk_id=chunk.chunk_id,
            slot_id=request.published.slot_id,
            send_peer_rank=request.send_peer_rank,
            subject="completion_queue_entry",
            value=chunk.byte_count,
        )
        request.completion_signal = signal
        return signal

    def poll(self, request: _IbverbsRequest) -> NcclStackEvent | None:
        if self._posted.get(request.request_id) is not request:
            raise RuntimeError("completion poll does not match a posted request")
        return request.completion_signal

    def retire(self, request: _IbverbsRequest) -> None:
        if self._posted.pop(request.request_id, None) is not request:
            raise RuntimeError("completion retirement does not match a posted request")


class _Ibverbs:
    def __init__(
        self,
        observer: _NcclStackObserver,
        completion_source: _NetworkCompletionSource,
    ):
        self._observer = observer
        self._completion_source = completion_source

    def post_send(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        published: _PublishedChunk,
        send_peer_rank: int,
    ) -> _IbverbsRequest:
        chunk = published.chunk
        post_call = self._observer.call(
            "wrap_ibv_post_send",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            channel_id=chunk.channel_id,
            chunk_id=chunk.chunk_id,
            slot_id=published.slot_id,
            send_peer_rank=send_peer_rank,
            value=chunk.byte_count,
        )
        doorbell = self._observer.signal(
            "simllmRnicRingDoorbell",
            NcclStackLane.RNIC,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            channel_id=chunk.channel_id,
            chunk_id=chunk.chunk_id,
            slot_id=published.slot_id,
            send_peer_rank=send_peer_rank,
            subject="doorbell",
            value=1,
        )
        request = _IbverbsRequest(
            request_id=(
                f"{operation_id}:c{chunk.channel_id}:k{chunk.chunk_id}:send"
            ),
            communicator=communicator,
            operation_id=operation_id,
            published=published,
            send_peer_rank=send_peer_rank,
            post_send_call=post_call,
            doorbell_signal=doorbell,
        )
        self._completion_source.register(request)
        return request

    def poll_cq(self, request: _IbverbsRequest) -> bool:
        if request.polled:
            raise RuntimeError(f"verbs request {request.request_id!r} was already polled")
        completion = self._completion_source.poll(request)
        if completion is None:
            return False
        self._observer.poll("wrap_ibv_poll_cq", NcclStackLane.CPU, completion)
        request.polled = True
        self._completion_source.retire(request)
        return True


@dataclass(frozen=True)
class _NcclNetRequest:
    request_id: str
    verbs_request: _IbverbsRequest


class _NcclNetPlugin:
    def __init__(self, observer: _NcclStackObserver, verbs: _Ibverbs):
        self._observer = observer
        self._verbs = verbs

    def isend(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        published: _PublishedChunk,
        send_peer_rank: int,
    ) -> _NcclNetRequest:
        chunk = published.chunk
        isend_call = self._observer.call(
            "ncclNet.isend",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            channel_id=chunk.channel_id,
            chunk_id=chunk.chunk_id,
            slot_id=published.slot_id,
            send_peer_rank=send_peer_rank,
            value=chunk.byte_count,
        )
        request = self._verbs.post_send(
            communicator,
            operation_id=operation_id,
            published=published,
            send_peer_rank=send_peer_rank,
        )
        if communicator.plugin_seam is not None:
            communicator.stack._record_nic_emission(
                communicator,
                operation_id=operation_id,
                published=published,
                send_peer_rank=send_peer_rank,
                isend_call=isend_call,
                verbs_request=request,
            )
        return _NcclNetRequest(request.request_id, request)

    def test(self, request: _NcclNetRequest) -> bool:
        verbs_request = request.verbs_request
        chunk = verbs_request.published.chunk
        self._observer.call(
            "ncclNet.test",
            NcclStackLane.CPU,
            rank=verbs_request.communicator.rank,
            communicator_id=verbs_request.communicator.communicator_id,
            operation_id=verbs_request.operation_id,
            channel_id=chunk.channel_id,
            chunk_id=chunk.chunk_id,
            slot_id=verbs_request.published.slot_id,
            send_peer_rank=verbs_request.send_peer_rank,
            value=chunk.byte_count,
        )
        return self._verbs.poll_cq(verbs_request)


@dataclass(frozen=True)
class _InflightSend:
    published: _PublishedChunk
    request: _NcclNetRequest


@dataclass
class _ProxyOperation:
    communicator: _NcclCommunicator
    operation_id: str
    total_chunks: int
    published: deque[_PublishedChunk] = field(default_factory=deque)
    inflight: deque[_InflightSend] = field(default_factory=deque)
    completed_chunks: int = 0


class _NcclProxyProgressEngine:
    """Default CPU-host proxy queue and independent progression loop."""

    def __init__(self, observer: _NcclStackObserver, net: _NcclNetPlugin):
        self._observer = observer
        self._net = net

    def save_op(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        total_chunks: int,
    ) -> _ProxyOperation:
        self._observer.call(
            "ncclProxySaveOp",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            send_peer_rank=communicator.logical_channels[0].send_peer,
            subject="proxy_operation",
            value=total_chunks,
        )
        return _ProxyOperation(communicator, operation_id, total_chunks)

    def progress(self, operation: _ProxyOperation) -> int:
        ready_completions = sum(
            item.request.verbs_request.completion_signal is not None
            for item in operation.inflight
        )
        if not operation.published and ready_completions == 0:
            return 0
        communicator = operation.communicator
        send_peer = communicator.logical_channels[0].send_peer
        self._observer.call(
            "ncclProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation.operation_id,
            send_peer_rank=send_peer,
        )
        self._observer.call(
            "sendProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation.operation_id,
            send_peer_rank=send_peer,
        )
        actions = 0
        while operation.published:
            published = operation.published.popleft()
            channel = communicator.gpu_channel(published.chunk.channel_id)
            self._observer.poll(
                "sendProxyProgress",
                NcclStackLane.CPU,
                published.tail_signal,
            )
            self._observer.poll(
                "sendProxyProgress",
                NcclStackLane.CPU,
                published.ready_signal,
            )
            request = self._net.isend(
                communicator,
                operation_id=operation.operation_id,
                published=published,
                send_peer_rank=channel.logical_channel.send_peer,
            )
            operation.inflight.append(_InflightSend(published, request))
            actions += 1
        while operation.inflight:
            inflight = operation.inflight[0]
            if inflight.request.verbs_request.completion_signal is None:
                break
            if not self._net.test(inflight.request):
                break
            operation.inflight.popleft()
            channel = communicator.gpu_channel(inflight.published.chunk.channel_id)
            channel.complete(
                communicator,
                operation_id=operation.operation_id,
                published=inflight.published,
            )
            operation.completed_chunks += 1
            actions += 1
        return actions


class _KernelExecution:
    def __init__(
        self,
        observer: _NcclStackObserver,
        communicator: _NcclCommunicator,
        operation_id: str,
        plan: _NcclCollectivePlan,
        proxy_operation: _ProxyOperation | None,
    ):
        self._observer = observer
        self._communicator = communicator
        self._operation_id = operation_id
        self._plan = plan
        self._proxy_operation = proxy_operation
        self._next_chunk = 0

    @property
    def done(self) -> bool:
        return self._next_chunk == len(self._plan.chunks)

    def progress(self, route: NcclRoute) -> int:
        produced = 0
        while self._next_chunk < len(self._plan.chunks):
            chunk = self._plan.chunks[self._next_chunk]
            channel = self._communicator.gpu_channel(chunk.channel_id)
            if route is NcclRoute.INTER_NODE and not channel.has_credit:
                break
            if route is NcclRoute.INTRA_NODE:
                peer_call = self._observer.call(
                    "genericOp",
                    NcclStackLane.GPU,
                    rank=self._communicator.rank,
                    communicator_id=self._communicator.communicator_id,
                    operation_id=self._operation_id,
                    channel_id=chunk.channel_id,
                    chunk_id=chunk.chunk_id,
                    send_peer_rank=channel.logical_channel.send_peer,
                    subject="nvlink",
                    value=chunk.byte_count,
                )
                if self._communicator.plugin_seam is not None:
                    self._communicator.stack._record_gpu_peer_emission(
                        self._communicator,
                        operation_id=self._operation_id,
                        chunk=chunk,
                        send_peer_rank=channel.logical_channel.send_peer,
                        peer_store_call=peer_call,
                    )
            else:
                if self._proxy_operation is None:
                    raise RuntimeError("inter-node kernel has no saved proxy operation")
                published = channel.publish(
                    self._communicator,
                    operation_id=self._operation_id,
                    chunk=chunk,
                )
                self._proxy_operation.published.append(published)
            self._next_chunk += 1
            produced += 1
        return produced


class _NcclCollectiveKernel:
    def __init__(self, observer: _NcclStackObserver):
        self._observer = observer

    def launch(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        plan: _NcclCollectivePlan,
        proxy_operation: _ProxyOperation | None,
    ) -> _KernelExecution:
        self._observer.call(
            "ncclLaunchKernel",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            value=len(plan.chunks),
        )
        self._observer.call(
            "ncclKernelMain",
            NcclStackLane.GPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            value=len(plan.chunks),
        )
        self._observer.call(
            "runRing",
            NcclStackLane.GPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            value=plan.step_count,
        )
        return _KernelExecution(
            self._observer,
            communicator,
            operation_id,
            plan,
            proxy_operation,
        )

    def complete(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        chunk_count: int,
    ) -> NcclStackEvent:
        return self._observer.signal(
            "simllmKernelComplete",
            NcclStackLane.GPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            subject="kernel_completion",
            value=chunk_count,
        )


class NcclStack:
    """One composed skeleton whose caller owns the virtual clock."""

    def __init__(self, *, clock: VirtualClock, config: NcclStackConfig | None = None):
        if not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a simllm.core.VirtualClock")
        self.clock = clock
        self.config = config or NcclStackConfig()
        self._observer = _NcclStackObserver(clock)
        self._planner = _NcclTrafficPlanner(self.config, self._observer)
        self._completion_source = _NetworkCompletionSource(self._observer)
        self._ibverbs = _Ibverbs(self._observer, self._completion_source)
        self._nccl_net = _NcclNetPlugin(self._observer, self._ibverbs)
        self._proxy = _NcclProxyProgressEngine(self._observer, self._nccl_net)
        self._kernel = _NcclCollectiveKernel(self._observer)
        self._packet_emissions: list[NcclNetPacketEmission] = []
        self._port_states: dict[str, _NcclPortEmissionState] = {}

    @property
    def events(self) -> tuple[NcclStackEvent, ...]:
        return self._observer.events

    @property
    def packet_emissions(self) -> tuple[NcclNetPacketEmission, ...]:
        return tuple(self._packet_emissions)

    def port_ledger(self, port_id: str) -> PacketPortLedger:
        state = self._port_states.get(port_id)
        if state is None:
            raise KeyError(f"unknown device emission port {port_id!r}")
        return state.ledger

    def port_snapshots(
        self,
        *,
        final: bool = False,
    ) -> tuple[tuple[str, PacketPortSnapshot], ...]:
        return tuple(
            (port_id, state.ledger.snapshot(final=final))
            for port_id, state in self._port_states.items()
        )

    def _ensure_port_state(
        self,
        target: NcclEmissionPortTarget,
    ) -> _NcclPortEmissionState:
        state = self._port_states.get(target.port_id)
        if state is None:
            state = _NcclPortEmissionState(target)
            self._port_states[target.port_id] = state
        else:
            state.check_compatible(target)
        return state

    def _record_nic_emission(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        published: _PublishedChunk,
        send_peer_rank: int,
        isend_call: NcclStackEvent,
        verbs_request: _IbverbsRequest,
    ) -> NcclNetPacketEmission:
        seam = communicator.plugin_seam
        assert seam is not None
        target = seam.require_enabled_port(NcclRoute.INTER_NODE, action="ncclNet.isend")
        state = self._ensure_port_state(target)
        chunk = published.chunk
        timestamp_ps = _integer(self.clock.now_ps, "clock.now_ps", nonnegative=True)
        extent_token, producer_id, attempts = state.admit_and_segment(
            target=target,
            payload_bytes=chunk.byte_count,
            timestamp_ps=timestamp_ps,
        )
        emission = NcclNetPacketEmission(
            emission_sequence=len(self._packet_emissions),
            timestamp_ps=timestamp_ps,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            rank=communicator.rank,
            send_peer_rank=send_peer_rank,
            route=NcclRoute.INTER_NODE,
            plugin_library=seam.plugin_library,
            channel_id=chunk.channel_id,
            chunk_id=chunk.chunk_id,
            slot_id=published.slot_id,
            payload_bytes=chunk.byte_count,
            port_id=target.port_id,
            device_kind=target.device_kind,
            port_protocol=target.protocol,
            mtu_bytes=target.mtu_bytes,
            extent_token=extent_token,
            producer_id=producer_id,
            attempts=attempts,
            nic_artifacts=NcclNicEmissionArtifacts(
                descriptor_id=verbs_request.request_id,
                isend_call_sequence=isend_call.sequence,
                post_send_call_sequence=verbs_request.post_send_call.sequence,
                doorbell_sequence=verbs_request.doorbell_signal.sequence,
                payload_dma_bytes=chunk.byte_count,
                payload_dma_source=seam.dev_comm_mode.payload_dma_source,
                dev_comm_mode=seam.dev_comm_mode,
                registered_buffer_id=communicator._active_buffer_id,
            ),
        )
        self._packet_emissions.append(emission)
        return emission

    def _record_gpu_peer_emission(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        chunk: _NcclChunk,
        send_peer_rank: int,
        peer_store_call: NcclStackEvent,
    ) -> NcclNetPacketEmission:
        seam = communicator.plugin_seam
        assert seam is not None
        target = seam.require_enabled_port(NcclRoute.INTRA_NODE, action="genericOp")
        state = self._ensure_port_state(target)
        timestamp_ps = _integer(self.clock.now_ps, "clock.now_ps", nonnegative=True)
        extent_token, producer_id, attempts = state.admit_and_segment(
            target=target,
            payload_bytes=chunk.byte_count,
            timestamp_ps=timestamp_ps,
        )
        emission = NcclNetPacketEmission(
            emission_sequence=len(self._packet_emissions),
            timestamp_ps=timestamp_ps,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            rank=communicator.rank,
            send_peer_rank=send_peer_rank,
            route=NcclRoute.INTRA_NODE,
            plugin_library=seam.plugin_library,
            channel_id=chunk.channel_id,
            chunk_id=chunk.chunk_id,
            slot_id=None,
            payload_bytes=chunk.byte_count,
            port_id=target.port_id,
            device_kind=target.device_kind,
            port_protocol=target.protocol,
            mtu_bytes=target.mtu_bytes,
            extent_token=extent_token,
            producer_id=producer_id,
            attempts=attempts,
            gpu_peer_artifacts=NcclGpuPeerStoreArtifacts(
                peer_store_call_sequence=peer_store_call.sequence,
                store_count=len(attempts),
                peer_store_bytes=chunk.byte_count,
                target_peer_rank=send_peer_rank,
                transport_protocol=target.protocol,
            ),
        )
        self._packet_emissions.append(emission)
        return emission


@dataclass
class _NcclCommunicator:
    stack: NcclStack
    communicator_id: str
    rank: int
    world_size: int
    logical_channels: tuple[_NcclLogicalChannel, ...]
    gpu_channels: tuple[_NcclGpuChannel, ...]
    gpu_recv_channels: tuple[_NcclGpuRecvChannel, ...] = ()
    #: opt-in gate: a collective must name a registered buffer to run
    require_buffer_registration: bool = False
    #: opt-in BACK-47 ncclNet plugin ABI seam and device port targets
    plugin_seam: NcclNetPluginSeam | None = None
    #: channels registered per buffer identity, in registration order
    registered_buffers: dict[str, tuple[int, ...]] = field(default_factory=dict)
    _active_op_start_seq: int = 0
    _active_buffer_id: str | None = None

    @property
    def packet_emissions(self) -> tuple[NcclNetPacketEmission, ...]:
        return tuple(
            item
            for item in self.stack.packet_emissions
            if item.communicator_id == self.communicator_id
        )

    def buffer_is_registered(self, buffer_id: str) -> bool:
        """Whether every channel of this communicator has registered a buffer."""

        channels = self.registered_buffers.get(buffer_id)
        if channels is None:
            return False
        return set(channels) == {
            channel.channel_id for channel in self.logical_channels
        }

    def gpu_channel(self, channel_id: int) -> _NcclGpuChannel:
        if channel_id < 0 or channel_id >= len(self.gpu_channels):
            raise ValueError(f"unknown NCCL channel {channel_id}")
        channel = self.gpu_channels[channel_id]
        if channel.logical_channel.channel_id != channel_id:
            raise RuntimeError("GPU channel order no longer matches channel identity")
        return channel

    def gpu_recv_channel(self, channel_id: int) -> _NcclGpuRecvChannel:
        if channel_id < 0 or channel_id >= len(self.gpu_recv_channels):
            raise ValueError(f"unknown NCCL receive channel {channel_id}")
        channel = self.gpu_recv_channels[channel_id]
        if channel.logical_channel.channel_id != channel_id:
            raise RuntimeError("GPU receive channel order no longer matches channel identity")
        return channel

    def snapshots(self) -> tuple[_NcclChannelSnapshot, ...]:
        return tuple(channel.snapshot() for channel in self.gpu_channels)


@dataclass(frozen=True)
class NcclRegistrationResult:
    """Structural result of one zero-time channel-and-buffer registration.

    ``declared_cost_ps`` is what one channel's registration is declared to
    cost, and ``total_declared_cost_ps`` is that cost across the channels this
    call registered. Neither value moves this stack's caller-owned clock: the
    seam declares the cost and the live chain spends it.
    """

    communicator_id: str
    buffer_id: str
    buffer_bytes: int
    channel_ids: tuple[int, ...]
    declared_cost_ps: int
    total_declared_cost_ps: int
    events: tuple[NcclStackEvent, ...]

    def __post_init__(self) -> None:
        if self.total_declared_cost_ps != self.declared_cost_ps * len(self.channel_ids):
            raise ValueError(
                "the declared registration total disagrees with its per-channel cost"
            )


@dataclass(frozen=True)
class NcclCollectiveResult:
    """Structural result of one zero-time collective call."""

    operation_id: str
    route: NcclRoute
    plan: _NcclCollectivePlan
    events: tuple[NcclStackEvent, ...]
    channel_snapshots: tuple[_NcclChannelSnapshot, ...]
    completion_event: NcclStackEvent
    packet_emissions: tuple[NcclNetPacketEmission, ...] = ()


def ncclCommInitRank(
    stack: NcclStack,
    *,
    nranks: int,
    communicator_id: str,
    rank: int,
    require_buffer_registration: bool = False,
    plugin_seam: NcclNetPluginSeam | None = None,
) -> _NcclCommunicator:
    """Create one rank-local communicator with the real API's call shape.

    ``require_buffer_registration`` is the opt-in interim gate of the
    2026-08-18 ruling: a collective on this communicator must name a buffer
    that :func:`ncclNetRegMr` has registered on every channel. It defaults to
    ``False``, and a communicator that leaves it alone emits exactly the events
    it emitted before this gate existed.

    ``plugin_seam`` is the opt-in ``BACK-47`` ``ncclNet``/``rccl-net`` plugin
    ABI contract. When ``None`` (the default), zero device packet emissions are
    recorded and no port gates apply.
    """

    if not isinstance(stack, NcclStack):
        raise TypeError("stack must be an NcclStack")
    nranks = _require_positive_integer("nranks", nranks)
    if nranks < 2:
        raise ValueError("nranks must be at least 2 for a ring communicator")
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < nranks:
        raise ValueError("rank must be an integer in [0, nranks)")
    communicator_id = _string(communicator_id, "communicator_id")
    if not isinstance(require_buffer_registration, bool):
        raise TypeError("require_buffer_registration must be a boolean")
    if plugin_seam is not None:
        if not isinstance(plugin_seam, NcclNetPluginSeam):
            raise TypeError("plugin_seam must be an NcclNetPluginSeam or None")
        for target in (plugin_seam.nic_port, plugin_seam.gpu_peer_port):
            if target is not None:
                existing = stack._port_states.get(target.port_id)
                if existing is not None:
                    existing.check_compatible(target)
    stack._observer.call(
        "ncclCommInitRank",
        NcclStackLane.CPU,
        rank=rank,
        communicator_id=communicator_id,
        value=nranks,
    )
    logical_channels = stack._planner.build_rings(
        rank=rank,
        world_size=nranks,
        communicator_id=communicator_id,
    )
    gpu_channels = tuple(
        _NcclGpuChannel(
            channel,
            stack.config.fifo_slots_per_channel,
            stack._observer,
        )
        for channel in logical_channels
    )
    gpu_recv_channels = tuple(
        _NcclGpuRecvChannel(
            channel,
            stack.config.fifo_slots_per_channel,
            stack._observer,
        )
        for channel in logical_channels
    )
    return _NcclCommunicator(
        stack=stack,
        communicator_id=communicator_id,
        rank=rank,
        world_size=nranks,
        logical_channels=logical_channels,
        gpu_channels=gpu_channels,
        gpu_recv_channels=gpu_recv_channels,
        require_buffer_registration=require_buffer_registration,
        plugin_seam=plugin_seam,
    )


def ncclNetRegMr(
    communicator: _NcclCommunicator,
    *,
    buffer_id: str,
    buffer_bytes: int,
    declared_cost_ps: int = 0,
) -> NcclRegistrationResult:
    """Register one destination buffer on every channel of a communicator.

    This mirrors the net plugin's ``regMr``, the entry NCCL calls so an RDMA
    NIC can prepare a buffer, paired with the channel FIFO the registered
    buffer will be posted from. A second registration of the same buffer is
    refused rather than silently re-charged: which events force a
    re-registration is a decision the traffic-owned ledger makes, not this
    seam.

    ``declared_cost_ps`` is carried through and published; it never advances
    the caller's clock, which stays this module's standing contract.
    """

    if not isinstance(communicator, _NcclCommunicator):
        raise TypeError("communicator must be returned by ncclCommInitRank")
    buffer_id = _string(buffer_id, "buffer_id")
    buffer_bytes = _require_positive_integer("buffer_bytes", buffer_bytes)
    _integer(declared_cost_ps, "declared_cost_ps", nonnegative=True)
    if buffer_id in communicator.registered_buffers:
        raise ValueError(
            f"buffer {buffer_id!r} is already registered on communicator "
            f"{communicator.communicator_id!r}"
        )
    if communicator.plugin_seam is not None:
        communicator.plugin_seam.require_enabled_port(
            NcclRoute.INTER_NODE,
            action="ncclNet.regMr",
        )
    stack = communicator.stack
    start_event = len(stack.events)
    channel_ids = []
    for channel in communicator.logical_channels:
        stack._observer.call(
            "ncclNet.regMr",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=f"register:{buffer_id}",
            channel_id=channel.channel_id,
            send_peer_rank=channel.send_peer,
            subject="memory_registration",
            value=buffer_bytes,
        )
        stack._observer.signal(
            "simllmChannelBufferRegistered",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=f"register:{buffer_id}",
            channel_id=channel.channel_id,
            send_peer_rank=channel.send_peer,
            subject="registration_complete",
            value=declared_cost_ps,
        )
        channel_ids.append(channel.channel_id)
    communicator.registered_buffers[buffer_id] = tuple(channel_ids)
    return NcclRegistrationResult(
        communicator_id=communicator.communicator_id,
        buffer_id=buffer_id,
        buffer_bytes=buffer_bytes,
        channel_ids=tuple(channel_ids),
        declared_cost_ps=declared_cost_ps,
        total_declared_cost_ps=declared_cost_ps * len(channel_ids),
        events=stack.events[start_event:],
    )


def _run_inter_node(
    communicator: _NcclCommunicator,
    *,
    operation_id: str,
    plan: _NcclCollectivePlan,
) -> NcclStackEvent:
    stack = communicator.stack
    proxy_operation = stack._proxy.save_op(
        communicator,
        operation_id=operation_id,
        total_chunks=len(plan.chunks),
    )
    execution = stack._kernel.launch(
        communicator,
        operation_id=operation_id,
        plan=plan,
        proxy_operation=proxy_operation,
    )
    while not execution.done:
        if execution.progress(NcclRoute.INTER_NODE) == 0:
            raise RuntimeError("kernel could not publish despite a drained proxy batch")
        if stack._proxy.progress(proxy_operation) == 0:
            raise RuntimeError("proxy did not consume a published kernel batch")
        requests = tuple(item.request.verbs_request for item in proxy_operation.inflight)
        if not requests:
            raise RuntimeError("proxy submission batch created no network requests")
        for request in requests:
            stack._completion_source.complete(request)
        if stack._proxy.progress(proxy_operation) == 0:
            raise RuntimeError("proxy did not consume a completed network batch")
    if proxy_operation.published or proxy_operation.inflight:
        raise RuntimeError("kernel completed with undrained proxy work")
    if proxy_operation.completed_chunks != len(plan.chunks):
        raise RuntimeError("proxy completion count disagrees with the plan")
    return stack._kernel.complete(
        communicator,
        operation_id=operation_id,
        chunk_count=len(plan.chunks),
    )


def _run_intra_node(
    communicator: _NcclCommunicator,
    *,
    operation_id: str,
    plan: _NcclCollectivePlan,
) -> NcclStackEvent:
    stack = communicator.stack
    execution = stack._kernel.launch(
        communicator,
        operation_id=operation_id,
        plan=plan,
        proxy_operation=None,
    )
    if execution.progress(NcclRoute.INTRA_NODE) != len(plan.chunks):
        raise RuntimeError("intra-node kernel did not consume the complete plan")
    return stack._kernel.complete(
        communicator,
        operation_id=operation_id,
        chunk_count=len(plan.chunks),
    )


def ncclAllReduce(
    communicator: _NcclCommunicator,
    *,
    payload_bytes: int,
    operation_id: str,
    route: NcclRoute,
    buffer_id: str | None = None,
) -> NcclCollectiveResult:
    """Plan and execute one name-mirrored, zero-time ring all-reduce.

    ``buffer_id`` names the destination buffer. It is required exactly when the
    communicator was built with ``require_buffer_registration``, which is the
    interim gate: a collective cannot run on memory the plugin has not
    registered. A communicator without that gate ignores the argument and
    behaves as it always has.
    """

    if not isinstance(communicator, _NcclCommunicator):
        raise TypeError("communicator must be returned by ncclCommInitRank")
    operation_id = _string(operation_id, "operation_id")
    if not isinstance(route, NcclRoute):
        raise TypeError("route must be an NcclRoute")
    if communicator.require_buffer_registration:
        if buffer_id is None:
            raise ValueError(
                f"communicator {communicator.communicator_id!r} requires buffer "
                "registration, so a collective must name its destination buffer"
            )
        buffer_id = _string(buffer_id, "buffer_id")
        if not communicator.buffer_is_registered(buffer_id):
            raise ValueError(
                f"buffer {buffer_id!r} is not registered on every channel of "
                f"communicator {communicator.communicator_id!r}: call "
                "ncclNetRegMr before the first collective that uses it"
            )
    elif buffer_id is not None:
        raise ValueError(
            "buffer_id names a registered buffer and requires a communicator "
            "built with require_buffer_registration"
        )
    layout = _validated_ring_layout(
        payload_bytes=payload_bytes,
        world_size=communicator.world_size,
        config=communicator.stack.config,
    )
    if communicator.plugin_seam is not None:
        communicator.plugin_seam.require_enabled_port(route, action="ncclAllReduce")
    start_event = len(communicator.stack.events)
    start_emission = len(communicator.stack.packet_emissions)
    communicator._active_op_start_seq = start_event
    communicator._active_buffer_id = buffer_id
    try:
        communicator.stack._observer.call(
            "ncclAllReduce",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            value=layout.payload_bytes,
        )
        plan = communicator.stack._planner.plan_all_reduce(
            communicator,
            operation_id=operation_id,
            layout=layout,
        )
        if route is NcclRoute.INTER_NODE:
            completion = _run_inter_node(
                communicator,
                operation_id=operation_id,
                plan=plan,
            )
        else:
            completion = _run_intra_node(
                communicator,
                operation_id=operation_id,
                plan=plan,
            )
    finally:
        communicator._active_buffer_id = None
    return NcclCollectiveResult(
        operation_id=operation_id,
        route=route,
        plan=plan,
        events=communicator.stack.events[start_event:],
        channel_snapshots=communicator.snapshots(),
        completion_event=completion,
        packet_emissions=communicator.stack.packet_emissions[start_emission:],
    )


@dataclass(frozen=True)
class _PostedRecvSlot:
    chunk: _NcclChunk
    slot_id: int
    receive_peer_rank: int


@dataclass
class _IbverbsRecvRequest:
    request_id: str
    communicator: _NcclCommunicator
    operation_id: str
    posted: _PostedRecvSlot
    doorbell_signal: NcclStackEvent
    completion_signal: NcclStackEvent | None = None
    polled: bool = False


class _NcclGpuRecvChannel:
    """Mutable authority for one receive connector and its FIFO slots."""

    def __init__(
        self,
        logical_channel: _NcclLogicalChannel,
        fifo_slots: int,
        observer: _NcclStackObserver,
    ):
        self.logical_channel = logical_channel
        self.head = 0
        self.tail = 0
        self.high_watermark = 0
        self.slots = [_NcclDataFifoSlot(index) for index in range(fifo_slots)]
        self._observer = observer

    @property
    def has_credit(self) -> bool:
        return self.tail - self.head < len(self.slots)

    def reserve_for_post(
        self,
        communicator: _NcclCommunicator,
        *,
        chunk: _NcclChunk,
        receive_peer_rank: int,
    ) -> _PostedRecvSlot:
        if chunk.channel_id != self.logical_channel.channel_id:
            raise ValueError("chunk assigned to the wrong GPU receive channel")
        if not self.has_credit:
            raise RuntimeError("NCCL receive FIFO is full")
        slot = self.slots[self.tail % len(self.slots)]
        if slot.ready:
            raise RuntimeError("NCCL receive FIFO slot is still occupied")
        if self.tail >= len(self.slots):
            if slot.head_signal is None:
                raise RuntimeError("reused NCCL receive FIFO slot has no head credit")
            if slot.head_signal.sequence >= communicator._active_op_start_seq:
                self._observer.poll(
                    "recvProxyProgress",
                    NcclStackLane.CPU,
                    slot.head_signal,
                    chunk_id=chunk.chunk_id,
                )
        slot.chunk_id = chunk.chunk_id
        slot.byte_count = chunk.byte_count
        slot.ready = True
        self.tail += 1
        self.high_watermark = max(self.high_watermark, self.tail - self.head)
        return _PostedRecvSlot(chunk, slot.slot_id, receive_peer_rank)

    def deliver_to_gpu(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        posted: _PostedRecvSlot,
    ) -> NcclStackEvent:
        return self._observer.signal(
            "recvProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            channel_id=posted.chunk.channel_id,
            chunk_id=posted.chunk.chunk_id,
            slot_id=posted.slot_id,
            receive_peer_rank=posted.receive_peer_rank,
            subject="tail_counter",
            value=self.tail,
        )

    def consume_on_gpu(
        self,
        communicator: _NcclCommunicator,
        *,
        operation_id: str,
        posted: _PostedRecvSlot,
        tail_signal: NcclStackEvent,
    ) -> None:
        slot = self.slots[posted.slot_id]
        if not slot.ready or slot.chunk_id != posted.chunk.chunk_id:
            raise RuntimeError("GPU receive consumption does not match ready slot")
        self._observer.poll(
            "waitPeer",
            NcclStackLane.GPU,
            tail_signal,
        )
        self._observer.call(
            "genericOp",
            NcclStackLane.GPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            channel_id=posted.chunk.channel_id,
            chunk_id=posted.chunk.chunk_id,
            slot_id=posted.slot_id,
            receive_peer_rank=posted.receive_peer_rank,
            subject="data_fifo_slot",
            value=posted.chunk.byte_count,
        )
        slot.ready = False
        slot.chunk_id = None
        slot.byte_count = 0
        self.head += 1
        slot.head_signal = self._observer.signal(
            "postPeer",
            NcclStackLane.GPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            channel_id=posted.chunk.channel_id,
            chunk_id=posted.chunk.chunk_id,
            slot_id=posted.slot_id,
            receive_peer_rank=posted.receive_peer_rank,
            subject="head_counter",
            value=self.head,
        )


def _validate_native_entry_inputs(
    communicator: _NcclCommunicator,
    *,
    payload_bytes: object,
    operation_id: str,
    route: NcclRoute,
    buffer_id: str | None,
) -> tuple[int, str, str | None]:
    if not isinstance(communicator, _NcclCommunicator):
        raise TypeError("communicator must be returned by ncclCommInitRank")
    payload = _require_nonnegative_payload_bytes(payload_bytes)
    op_id = _string(operation_id, "operation_id")
    if not isinstance(route, NcclRoute):
        raise TypeError("route must be an NcclRoute")
    checked_buf: str | None = None
    if communicator.require_buffer_registration:
        if buffer_id is None:
            raise ValueError(
                f"communicator {communicator.communicator_id!r} requires buffer "
                "registration, so a collective must name its destination buffer"
            )
        checked_buf = _string(buffer_id, "buffer_id")
        if not communicator.buffer_is_registered(checked_buf):
            raise ValueError(
                f"buffer {checked_buf!r} is not registered on every channel of "
                f"communicator {communicator.communicator_id!r}: call "
                "ncclNetRegMr before the first collective that uses it"
            )
    elif buffer_id is not None:
        raise ValueError(
            "buffer_id names a registered buffer and requires a communicator "
            "built with require_buffer_registration"
        )
    return payload, op_id, checked_buf


def _publish_send_chunk_with_peer(
    channel: _NcclGpuChannel,
    communicator: _NcclCommunicator,
    *,
    operation_id: str,
    chunk: _NcclChunk,
    send_peer_rank: int,
) -> _PublishedChunk:
    if chunk.channel_id != channel.logical_channel.channel_id:
        raise ValueError("chunk assigned to the wrong GPU channel")
    if not channel.has_credit:
        raise RuntimeError("NCCL send FIFO is full")
    slot = channel.slots[channel.tail % len(channel.slots)]
    if slot.ready:
        raise RuntimeError("NCCL send FIFO slot is still ready")
    if channel.tail >= len(channel.slots):
        if slot.head_signal is None:
            raise RuntimeError("reused NCCL send FIFO slot has no head credit")
        if slot.head_signal.sequence >= communicator._active_op_start_seq:
            channel._observer.poll(
                "waitPeer",
                NcclStackLane.GPU,
                slot.head_signal,
                chunk_id=chunk.chunk_id,
            )
    slot.chunk_id = chunk.chunk_id
    slot.byte_count = chunk.byte_count
    slot.ready = True
    ready_signal = channel._observer.signal(
        "waitPeer",
        NcclStackLane.GPU,
        rank=communicator.rank,
        communicator_id=communicator.communicator_id,
        operation_id=operation_id,
        channel_id=chunk.channel_id,
        chunk_id=chunk.chunk_id,
        slot_id=slot.slot_id,
        send_peer_rank=send_peer_rank,
        subject="ready_flag",
        value=1,
    )
    channel._observer.call(
        "genericOp",
        NcclStackLane.GPU,
        rank=communicator.rank,
        communicator_id=communicator.communicator_id,
        operation_id=operation_id,
        channel_id=chunk.channel_id,
        chunk_id=chunk.chunk_id,
        slot_id=slot.slot_id,
        send_peer_rank=send_peer_rank,
        subject="data_fifo_slot",
        value=chunk.byte_count,
    )
    channel.tail += 1
    channel.high_watermark = max(channel.high_watermark, channel.tail - channel.head)
    tail_signal = channel._observer.signal(
        "postPeer",
        NcclStackLane.GPU,
        rank=communicator.rank,
        communicator_id=communicator.communicator_id,
        operation_id=operation_id,
        channel_id=chunk.channel_id,
        chunk_id=chunk.chunk_id,
        slot_id=slot.slot_id,
        send_peer_rank=send_peer_rank,
        subject="tail_counter",
        value=channel.tail,
    )
    return _PublishedChunk(chunk, slot.slot_id, ready_signal, tail_signal)


def _complete_send_chunk_with_peer(
    channel: _NcclGpuChannel,
    communicator: _NcclCommunicator,
    *,
    operation_id: str,
    published: _PublishedChunk,
    send_peer_rank: int,
) -> None:
    slot = channel.slots[published.slot_id]
    if not slot.ready or slot.chunk_id != published.chunk.chunk_id:
        raise RuntimeError("proxy completion does not match the ready FIFO slot")
    if channel.head >= channel.tail:
        raise RuntimeError("send connector head cannot advance beyond tail")
    slot.ready = False
    slot.chunk_id = None
    slot.byte_count = 0
    channel._observer.signal(
        "sendProxyProgress",
        NcclStackLane.CPU,
        rank=communicator.rank,
        communicator_id=communicator.communicator_id,
        operation_id=operation_id,
        channel_id=published.chunk.channel_id,
        chunk_id=published.chunk.chunk_id,
        slot_id=published.slot_id,
        send_peer_rank=send_peer_rank,
        subject="ready_flag",
        value=0,
    )
    channel.head += 1
    slot.head_signal = channel._observer.signal(
        "sendProxyProgress",
        NcclStackLane.CPU,
        rank=communicator.rank,
        communicator_id=communicator.communicator_id,
        operation_id=operation_id,
        channel_id=published.chunk.channel_id,
        chunk_id=published.chunk.chunk_id,
        slot_id=published.slot_id,
        send_peer_rank=send_peer_rank,
        subject="head_counter",
        value=channel.head,
    )


def _run_inter_node_send_leg(
    communicator: _NcclCommunicator,
    *,
    operation_id: str,
    chunks: Sequence[_NcclChunk],
    send_peer_rank: int,
) -> None:
    stack = communicator.stack
    obs = stack._observer
    next_idx = 0
    total = len(chunks)
    while next_idx < total:
        published_batch: list[_PublishedChunk] = []
        while next_idx < total:
            chunk = chunks[next_idx]
            channel = communicator.gpu_channel(chunk.channel_id)
            if not channel.has_credit:
                break
            published_batch.append(
                _publish_send_chunk_with_peer(
                    channel,
                    communicator,
                    operation_id=operation_id,
                    chunk=chunk,
                    send_peer_rank=send_peer_rank,
                )
            )
            next_idx += 1
        if not published_batch:
            raise RuntimeError("send leg could not publish despite drained FIFO")
        obs.call(
            "ncclProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            send_peer_rank=send_peer_rank,
        )
        obs.call(
            "sendProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            send_peer_rank=send_peer_rank,
        )
        inflight: list[_InflightSend] = []
        for pub in published_batch:
            obs.poll("sendProxyProgress", NcclStackLane.CPU, pub.tail_signal)
            obs.poll("sendProxyProgress", NcclStackLane.CPU, pub.ready_signal)
            net_req = stack._nccl_net.isend(
                communicator,
                operation_id=operation_id,
                published=pub,
                send_peer_rank=send_peer_rank,
            )
            inflight.append(_InflightSend(pub, net_req))
        for item in inflight:
            stack._completion_source.complete(item.request.verbs_request)
        obs.call(
            "ncclProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            send_peer_rank=send_peer_rank,
        )
        obs.call(
            "sendProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            send_peer_rank=send_peer_rank,
        )
        for item in inflight:
            if not stack._nccl_net.test(item.request):
                raise RuntimeError("send leg network completion was not ready")
            channel = communicator.gpu_channel(item.published.chunk.channel_id)
            _complete_send_chunk_with_peer(
                channel,
                communicator,
                operation_id=operation_id,
                published=item.published,
                send_peer_rank=send_peer_rank,
            )


def _run_inter_node_recv_leg(
    communicator: _NcclCommunicator,
    *,
    operation_id: str,
    chunks: Sequence[_NcclChunk],
    receive_peer_rank: int,
) -> None:
    stack = communicator.stack
    obs = stack._observer
    next_idx = 0
    total = len(chunks)
    while next_idx < total:
        obs.call(
            "ncclProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            receive_peer_rank=receive_peer_rank,
        )
        obs.call(
            "recvProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            receive_peer_rank=receive_peer_rank,
        )
        inflight: list[_IbverbsRecvRequest] = []
        while next_idx < total:
            chunk = chunks[next_idx]
            rchan = communicator.gpu_recv_channel(chunk.channel_id)
            if not rchan.has_credit:
                break
            posted = rchan.reserve_for_post(
                communicator,
                chunk=chunk,
                receive_peer_rank=receive_peer_rank,
            )
            obs.call(
                "ncclNet.irecv",
                NcclStackLane.CPU,
                rank=communicator.rank,
                communicator_id=communicator.communicator_id,
                operation_id=operation_id,
                channel_id=chunk.channel_id,
                chunk_id=chunk.chunk_id,
                slot_id=posted.slot_id,
                receive_peer_rank=receive_peer_rank,
                value=chunk.byte_count,
            )
            obs.call(
                "wrap_ibv_post_recv",
                NcclStackLane.CPU,
                rank=communicator.rank,
                communicator_id=communicator.communicator_id,
                operation_id=operation_id,
                channel_id=chunk.channel_id,
                chunk_id=chunk.chunk_id,
                slot_id=posted.slot_id,
                receive_peer_rank=receive_peer_rank,
                value=chunk.byte_count,
            )
            doorbell = obs.signal(
                "simllmRnicRingDoorbell",
                NcclStackLane.RNIC,
                rank=communicator.rank,
                communicator_id=communicator.communicator_id,
                operation_id=operation_id,
                channel_id=chunk.channel_id,
                chunk_id=chunk.chunk_id,
                slot_id=posted.slot_id,
                receive_peer_rank=receive_peer_rank,
                subject="doorbell",
                value=1,
            )
            inflight.append(
                _IbverbsRecvRequest(
                    request_id=f"{operation_id}:c{chunk.channel_id}:k{chunk.chunk_id}:recv",
                    communicator=communicator,
                    operation_id=operation_id,
                    posted=posted,
                    doorbell_signal=doorbell,
                )
            )
            next_idx += 1
        if not inflight:
            raise RuntimeError("receive leg could not post despite drained FIFO")
        for req in inflight:
            req.completion_signal = obs.signal(
                "simllmNetworkComplete",
                NcclStackLane.RNIC,
                rank=communicator.rank,
                communicator_id=communicator.communicator_id,
                operation_id=operation_id,
                channel_id=req.posted.chunk.channel_id,
                chunk_id=req.posted.chunk.chunk_id,
                slot_id=req.posted.slot_id,
                receive_peer_rank=receive_peer_rank,
                subject="completion_queue_entry",
                value=req.posted.chunk.byte_count,
            )
        obs.call(
            "ncclProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            receive_peer_rank=receive_peer_rank,
        )
        obs.call(
            "recvProxyProgress",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            receive_peer_rank=receive_peer_rank,
        )
        delivered: list[tuple[_PostedRecvSlot, NcclStackEvent]] = []
        for req in inflight:
            assert req.completion_signal is not None
            obs.call(
                "ncclNet.test",
                NcclStackLane.CPU,
                rank=communicator.rank,
                communicator_id=communicator.communicator_id,
                operation_id=operation_id,
                channel_id=req.posted.chunk.channel_id,
                chunk_id=req.posted.chunk.chunk_id,
                slot_id=req.posted.slot_id,
                receive_peer_rank=receive_peer_rank,
                value=req.posted.chunk.byte_count,
            )
            obs.poll("wrap_ibv_poll_cq", NcclStackLane.CPU, req.completion_signal)
            req.polled = True
            rchan = communicator.gpu_recv_channel(req.posted.chunk.channel_id)
            tail_sig = rchan.deliver_to_gpu(
                communicator,
                operation_id=operation_id,
                posted=req.posted,
            )
            delivered.append((req.posted, tail_sig))
        for posted, tail_sig in delivered:
            rchan = communicator.gpu_recv_channel(posted.chunk.channel_id)
            rchan.consume_on_gpu(
                communicator,
                operation_id=operation_id,
                posted=posted,
                tail_signal=tail_sig,
            )


def _execute_flexible_plan(
    communicator: _NcclCommunicator,
    *,
    operation_id: str,
    route: NcclRoute,
    plan: _NcclCollectivePlan,
    device_runner: str,
    device_runner_value: int,
    send_peer_rank: int | None,
    receive_peer_rank: int | None,
) -> NcclStackEvent:
    stack = communicator.stack
    obs = stack._observer
    if route is NcclRoute.INTER_NODE and plan.chunks:
        obs.call(
            "ncclProxySaveOp",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=operation_id,
            send_peer_rank=send_peer_rank,
            receive_peer_rank=receive_peer_rank,
            subject="proxy_operation",
            value=len(plan.chunks),
        )
    obs.call(
        "ncclLaunchKernel",
        NcclStackLane.CPU,
        rank=communicator.rank,
        communicator_id=communicator.communicator_id,
        operation_id=operation_id,
        send_peer_rank=send_peer_rank,
        receive_peer_rank=receive_peer_rank,
        value=len(plan.chunks),
    )
    obs.call(
        "ncclKernelMain",
        NcclStackLane.GPU,
        rank=communicator.rank,
        communicator_id=communicator.communicator_id,
        operation_id=operation_id,
        send_peer_rank=send_peer_rank,
        receive_peer_rank=receive_peer_rank,
        value=len(plan.chunks),
    )
    obs.call(
        device_runner,
        NcclStackLane.GPU,
        rank=communicator.rank,
        communicator_id=communicator.communicator_id,
        operation_id=operation_id,
        send_peer_rank=send_peer_rank,
        receive_peer_rank=receive_peer_rank,
        value=device_runner_value,
    )
    if plan.chunks:
        if route is NcclRoute.INTRA_NODE:
            for chunk in plan.chunks:
                peer_call = obs.call(
                    "genericOp",
                    NcclStackLane.GPU,
                    rank=communicator.rank,
                    communicator_id=communicator.communicator_id,
                    operation_id=operation_id,
                    channel_id=chunk.channel_id,
                    chunk_id=chunk.chunk_id,
                    send_peer_rank=send_peer_rank,
                    receive_peer_rank=receive_peer_rank,
                    subject="nvlink",
                    value=chunk.byte_count,
                )
                if communicator.plugin_seam is not None and send_peer_rank is not None:
                    stack._record_gpu_peer_emission(
                        communicator,
                        operation_id=operation_id,
                        chunk=chunk,
                        send_peer_rank=send_peer_rank,
                        peer_store_call=peer_call,
                    )
        else:
            if receive_peer_rank is not None and send_peer_rank is None:
                _run_inter_node_recv_leg(
                    communicator,
                    operation_id=operation_id,
                    chunks=plan.chunks,
                    receive_peer_rank=receive_peer_rank,
                )
            elif send_peer_rank is not None and receive_peer_rank is None:
                _run_inter_node_send_leg(
                    communicator,
                    operation_id=operation_id,
                    chunks=plan.chunks,
                    send_peer_rank=send_peer_rank,
                )
            elif send_peer_rank is not None and receive_peer_rank is not None:
                if device_runner == "runRing" and plan.step_count == 1:
                    # Interior broadcast rank receives from upstream and forwards downstream.
                    _run_inter_node_recv_leg(
                        communicator,
                        operation_id=operation_id,
                        chunks=plan.chunks,
                        receive_peer_rank=receive_peer_rank,
                    )
                _run_inter_node_send_leg(
                    communicator,
                    operation_id=operation_id,
                    chunks=plan.chunks,
                    send_peer_rank=send_peer_rank,
                )
    return stack._kernel.complete(
        communicator,
        operation_id=operation_id,
        chunk_count=len(plan.chunks),
    )


def ncclAllGather(
    communicator: _NcclCommunicator,
    *,
    payload_bytes: int,
    operation_id: str,
    route: NcclRoute,
    buffer_id: str | None = None,
) -> NcclCollectiveResult:
    """Plan and execute one name-mirrored, zero-time ring all-gather.

    ``payload_bytes`` is this rank's input slice; each rank transmits
    ``(world_size - 1) * payload_bytes`` across ``world_size - 1`` ring steps.
    Zero payloads and arbitrary positive byte counts are represented explicitly.
    """

    payload, op_id, checked_buf = _validate_native_entry_inputs(
        communicator,
        payload_bytes=payload_bytes,
        operation_id=operation_id,
        route=route,
        buffer_id=buffer_id,
    )
    send_peer = communicator.logical_channels[0].send_peer
    recv_peer = communicator.logical_channels[0].receive_peer
    step_count = 0 if payload == 0 else (communicator.world_size - 1)
    wire_bytes = step_count * payload
    if communicator.plugin_seam is not None and payload > 0:
        communicator.plugin_seam.require_enabled_port(route, action="ncclAllGather")
    start_event = len(communicator.stack.events)
    start_emission = len(communicator.stack.packet_emissions)
    communicator._active_op_start_seq = start_event
    communicator._active_buffer_id = checked_buf
    try:
        communicator.stack._observer.call(
            "ncclAllGather",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=op_id,
            send_peer_rank=send_peer,
            receive_peer_rank=recv_peer,
            value=payload,
        )
        plan = communicator.stack._planner.plan_flexible_collective(
            communicator,
            operation_id=op_id,
            payload_bytes=payload,
            step_count=step_count,
            step_bytes=payload,
            wire_bytes=wire_bytes,
            phase="all_gather",
            is_p2p=False,
            send_peer_rank=send_peer,
            receive_peer_rank=recv_peer,
        )
        completion = _execute_flexible_plan(
            communicator,
            operation_id=op_id,
            route=route,
            plan=plan,
            device_runner="runRing",
            device_runner_value=step_count,
            send_peer_rank=send_peer,
            receive_peer_rank=recv_peer,
        )
    finally:
        communicator._active_buffer_id = None
    return NcclCollectiveResult(
        operation_id=op_id,
        route=route,
        plan=plan,
        events=communicator.stack.events[start_event:],
        channel_snapshots=communicator.snapshots(),
        completion_event=completion,
        packet_emissions=communicator.stack.packet_emissions[start_emission:],
    )


def ncclBroadcast(
    communicator: _NcclCommunicator,
    *,
    payload_bytes: int,
    root: int,
    operation_id: str,
    route: NcclRoute,
    buffer_id: str | None = None,
) -> NcclCollectiveResult:
    """Plan and execute one name-mirrored, zero-time pipeline-ring broadcast."""

    payload, op_id, checked_buf = _validate_native_entry_inputs(
        communicator,
        payload_bytes=payload_bytes,
        operation_id=operation_id,
        route=route,
        buffer_id=buffer_id,
    )
    checked_root = _require_member_rank("root", root, communicator.world_size)
    ring_distance = (communicator.rank - checked_root) % communicator.world_size
    send_peer = (
        None
        if ring_distance == communicator.world_size - 1
        else (communicator.rank + 1) % communicator.world_size
    )
    recv_peer = (
        None
        if ring_distance == 0
        else (communicator.rank - 1) % communicator.world_size
    )
    step_count = 0 if payload == 0 else 1
    wire_bytes = step_count * payload
    if communicator.plugin_seam is not None and payload > 0 and send_peer is not None:
        communicator.plugin_seam.require_enabled_port(route, action="ncclBroadcast")
    start_event = len(communicator.stack.events)
    start_emission = len(communicator.stack.packet_emissions)
    communicator._active_op_start_seq = start_event
    communicator._active_buffer_id = checked_buf
    try:
        communicator.stack._observer.call(
            "ncclBroadcast",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=op_id,
            send_peer_rank=send_peer,
            receive_peer_rank=recv_peer,
            value=payload,
        )
        plan = communicator.stack._planner.plan_flexible_collective(
            communicator,
            operation_id=op_id,
            payload_bytes=payload,
            step_count=step_count,
            step_bytes=payload,
            wire_bytes=wire_bytes,
            phase="broadcast",
            is_p2p=False,
            send_peer_rank=send_peer,
            receive_peer_rank=recv_peer,
        )
        completion = _execute_flexible_plan(
            communicator,
            operation_id=op_id,
            route=route,
            plan=plan,
            device_runner="runRing",
            device_runner_value=step_count,
            send_peer_rank=send_peer,
            receive_peer_rank=recv_peer,
        )
    finally:
        communicator._active_buffer_id = None
    return NcclCollectiveResult(
        operation_id=op_id,
        route=route,
        plan=plan,
        events=communicator.stack.events[start_event:],
        channel_snapshots=communicator.snapshots(),
        completion_event=completion,
        packet_emissions=communicator.stack.packet_emissions[start_emission:],
    )


def ncclSend(
    communicator: _NcclCommunicator,
    *,
    payload_bytes: int,
    peer: int,
    operation_id: str,
    route: NcclRoute,
    buffer_id: str | None = None,
) -> NcclCollectiveResult:
    """Plan and execute one name-mirrored, zero-time point-to-point send."""

    payload, op_id, checked_buf = _validate_native_entry_inputs(
        communicator,
        payload_bytes=payload_bytes,
        operation_id=operation_id,
        route=route,
        buffer_id=buffer_id,
    )
    checked_peer = _require_member_rank("peer", peer, communicator.world_size)
    step_count = 0 if payload == 0 else 1
    if communicator.plugin_seam is not None and payload > 0:
        communicator.plugin_seam.require_enabled_port(route, action="ncclSend")
    start_event = len(communicator.stack.events)
    start_emission = len(communicator.stack.packet_emissions)
    communicator._active_op_start_seq = start_event
    communicator._active_buffer_id = checked_buf
    try:
        communicator.stack._observer.call(
            "ncclSend",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=op_id,
            send_peer_rank=checked_peer,
            receive_peer_rank=None,
            value=payload,
        )
        plan = communicator.stack._planner.plan_flexible_collective(
            communicator,
            operation_id=op_id,
            payload_bytes=payload,
            step_count=step_count,
            step_bytes=payload,
            wire_bytes=payload,
            phase="send",
            is_p2p=True,
            send_peer_rank=checked_peer,
            receive_peer_rank=None,
        )
        completion = _execute_flexible_plan(
            communicator,
            operation_id=op_id,
            route=route,
            plan=plan,
            device_runner="runSend",
            device_runner_value=len(plan.chunks),
            send_peer_rank=checked_peer,
            receive_peer_rank=None,
        )
    finally:
        communicator._active_buffer_id = None
    return NcclCollectiveResult(
        operation_id=op_id,
        route=route,
        plan=plan,
        events=communicator.stack.events[start_event:],
        channel_snapshots=communicator.snapshots(),
        completion_event=completion,
        packet_emissions=communicator.stack.packet_emissions[start_emission:],
    )


def ncclRecv(
    communicator: _NcclCommunicator,
    *,
    payload_bytes: int,
    peer: int,
    operation_id: str,
    route: NcclRoute,
    buffer_id: str | None = None,
) -> NcclCollectiveResult:
    """Plan and execute one name-mirrored, zero-time point-to-point receive."""

    payload, op_id, checked_buf = _validate_native_entry_inputs(
        communicator,
        payload_bytes=payload_bytes,
        operation_id=operation_id,
        route=route,
        buffer_id=buffer_id,
    )
    checked_peer = _require_member_rank("peer", peer, communicator.world_size)
    step_count = 0 if payload == 0 else 1
    start_event = len(communicator.stack.events)
    start_emission = len(communicator.stack.packet_emissions)
    communicator._active_op_start_seq = start_event
    communicator._active_buffer_id = checked_buf
    try:
        communicator.stack._observer.call(
            "ncclRecv",
            NcclStackLane.CPU,
            rank=communicator.rank,
            communicator_id=communicator.communicator_id,
            operation_id=op_id,
            send_peer_rank=None,
            receive_peer_rank=checked_peer,
            value=payload,
        )
        plan = communicator.stack._planner.plan_flexible_collective(
            communicator,
            operation_id=op_id,
            payload_bytes=payload,
            step_count=step_count,
            step_bytes=payload,
            wire_bytes=payload,
            phase="recv",
            is_p2p=True,
            send_peer_rank=None,
            receive_peer_rank=checked_peer,
        )
        completion = _execute_flexible_plan(
            communicator,
            operation_id=op_id,
            route=route,
            plan=plan,
            device_runner="runRecv",
            device_runner_value=len(plan.chunks),
            send_peer_rank=None,
            receive_peer_rank=checked_peer,
        )
    finally:
        communicator._active_buffer_id = None
    return NcclCollectiveResult(
        operation_id=op_id,
        route=route,
        plan=plan,
        events=communicator.stack.events[start_event:],
        channel_snapshots=communicator.snapshots(),
        completion_event=completion,
        packet_emissions=communicator.stack.packet_emissions[start_emission:],
    )


__all__ = [
    "NCCL_NET_KNOWN_EXPORTS",
    "NCCL_NET_PACKET_EMISSION_SCHEMA",
    "NCCL_NET_PLUGIN_SEAM_SCHEMA",
    "NCCL_NET_REQUIRED_EXPORTS",
    "NCCL_STACK_EVENT_SCHEMA",
    "NcclCollectiveResult",
    "NcclEmissionPortTarget",
    "NcclGpuPeerStoreArtifacts",
    "NcclNetDevCommMode",
    "NcclNetPacketEmission",
    "NcclNetPluginLibrary",
    "NcclNetPluginSeam",
    "NcclNicEmissionArtifacts",
    "NcclPacketAttemptIdentity",
    "NcclRegistrationResult",
    "NcclRoute",
    "NcclStack",
    "NcclStackConfig",
    "NcclStackEvent",
    "NcclStackEventKind",
    "NcclStackLane",
    "ncclAllGather",
    "ncclAllReduce",
    "ncclBroadcast",
    "ncclCommInitRank",
    "ncclNetRegMr",
    "ncclRecv",
    "ncclSend",
    "nccl_net_packet_emission_from_json",
    "nccl_net_packet_emission_to_json",
    "nccl_net_packet_emissions_from_json",
    "nccl_net_packet_emissions_to_json",
    "nccl_stack_event_from_json",
    "nccl_stack_event_to_json",
    "nccl_stack_events_from_json",
    "nccl_stack_events_to_json",
    "validate_nccl_net_packet_emissions",
    "validate_nccl_stack_events",
]
