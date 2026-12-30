"""GPU device composition with typed PCIe and NVLink ports (COMP-34).

The NIC has been a device with typed ports since BACK-18: ``RnicDevice`` is
composed from a work-queue core plus optional modules, and a disabled module
keeps its interface with its parameters inert or explicitly rejected. The GPU
was a calibration profile carrying two separate link mechanisms with no port
object over them. This module adds that object, and only that object.

The mechanisms stay authoritative and unchanged:

- the host link is priced by the per-direction copy-engine profiles
  (:class:`~simllm.compute.gpu_model.CopyDirectionProfile` inside
  :class:`~simllm.compute.gpu_model.CopyEngineProfile`, serviced by
  :class:`~simllm.compute.gpu_model.CopyEngineServiceModel`),
- the peer link is priced by the flat per-GPU NVLink egress cursor
  (:class:`~simllm.compute.gpu_model.NvlinkProfile`) for SM stores and by the
  peer copy direction for copy-engine peer transfers.

A port carries protocol identity, direction, ceiling, declared capabilities and
the provenance of that ceiling, behind one versioned configuration. It is not a
second timing mechanism, and it never introduces a rate of its own: with no
declared ceiling, :attr:`GpuDevice.architecture` is the input architecture
object itself, so every accepted timestamp, counter and byte count is
reproduced exactly.

Two semantics are load bearing and are easy to get wrong:

1. **A disabled port is a declaration that is absent, not a mechanism that is
   off.** Disabling a port never rescopes the copy engine or the egress cursor:
   the pre-existing mechanism stays exactly as it is and stays authoritative,
   the port keeps its interface and is still reported with a not-applicable
   applicability, its own parameters are inert, and any request made of the
   port is rejected with a diagnostic naming it.
2. **Reading a ceiling is not declaring one.** A port with no declared ceiling
   reads its effective ceiling out of the mechanism it wraps and carries
   ``CALIBRATION_DERIVED`` provenance. A port with a declared ceiling replaces
   the mechanism parameter for the directions that port carries, and only
   those, and the derived architecture is renamed so no artifact can claim the
   base profile identity while carrying a rescoped parameter.

A declared ceiling also carries the confidence its rescoped estimates may claim
and the date it was declared, because a rescoped calibration must not keep the
uncertainty the base calibration earned by measurement. See
:func:`_rescoped_uncertainty` for the rule and
:meth:`GpuDevice._effective_architecture` for the derived provenance, which
folds the declared ceiling's reference into the emitted reference list.

Everything a port cannot do fails closed at configuration time rather than at
first use: a capability with no mechanism behind it, an xGMI or UALink port
(COMP-35 owns vendor instantiation for both), a peer-store port on a calibration
with no NVLink profile, a copy direction the engine does not declare, a
bidirectional port that names only part of its own link, or two ports claiming
one mechanism.

Error taxonomy, following `gpu_model`: a pure type mistake (a field that is not
the required record, enum or string type) raises ``TypeError``, every
configuration violation raises ``ValueError``, and ``KeyError`` is reserved for
looking up an identifier that was never declared. The combined text helpers
reject a non-string with ``TypeError`` and an empty string with ``ValueError``.

Scope boundary. Peer topology, per-link routing, ingress service and reduction
lanes stay with COMP-31. Making the ABI v2 packet vocabulary reachable from a
non-wire port stays with BACK-48, so the transport-control capabilities are
declared here only so a request for one is rejected by name.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum

from simllm.compute.crossbar import (
    XpuCrossbarConfig,
    XpuStreamingCrossbar,
    XpuSubsystemEndpoint,
    XpuSubsystemKind,
)
from simllm.compute.gpu_model import (
    CopyDirection,
    CopyEngineProfile,
    CopyEngineServiceModel,
    GpuArchitectureProfile,
    NvlinkProfile,
    SmSchedulerModel,
)

GPU_DEVICE_IMPLEMENTATION = "simllm-gpu-device-v1"
GPU_DEVICE_CONFIG_VERSION = 1
GPU_PORT_CONFIG_VERSION = 1
UALINK_1_0_DATA_GTPS = 200.0
UALINK_1_0_SIGNALING_GTPS = 212.5


class GpuCollectiveProducer(str, Enum):
    """Collective communication software stack driving a device's peer ports."""

    NCCL = "nccl"
    RCCL = "rccl"


class GpuPortProtocol(str, Enum):
    """Wire protocol a port speaks.

    ``XGMI`` and ``UALINK`` are nameable so an AMD topology and a UALink peer
    fabric can be described, but a port that claims either is rejected: neither
    has a first-party measurement or a declared profile in this repository, and
    COMP-35 owns vendor instantiation for both. Naming a protocol is not
    supporting it; see :data:`_UNPROFILED_PEER_PROTOCOLS`.
    """

    PCIE = "pcie"
    NVLINK_C2C = "nvlink_c2c"
    NVLINK = "nvlink"
    XGMI = "xgmi"
    UALINK = "ualink"


class GpuPortRole(str, Enum):
    """Which link of the port taxonomy a port sits on."""

    HOST_LINK = "host_link"
    PEER_LINK = "peer_link"


class GpuPortDirection(str, Enum):
    """Direction relative to the GPU that owns the port.

    ``INGRESS`` enters the GPU, ``EGRESS`` leaves it. A link that is measured
    asymmetric is expressed as two ports rather than one bidirectional port, so
    a single host rate can never be applied to the direction it does not fit.
    """

    INGRESS = "ingress"
    EGRESS = "egress"
    BIDIRECTIONAL = "bidirectional"


class GpuPortCapability(str, Enum):
    """What a port advertises.

    Scalar copy and peer-store service bind to GpuDevice. Physical peer packet
    service binds to GpuPeerPacketSession with explicit attachments. Transport
    controls remain explicit rejections because the peer runtime has no such
    mechanism.
    """

    COPY_ENGINE_TRANSFER = "copy_engine_transfer"
    PEER_STORE_EGRESS = "peer_store_egress"
    PEER_PACKET_SERVICE = "peer_packet_service"
    CEILING_OVERRIDE = "ceiling_override"
    ECN_MARKING = "ecn_marking"
    PRIORITY_FLOW_CONTROL = "priority_flow_control"
    CONGESTION_NOTIFICATION = "congestion_notification"


class GpuPortCeilingProvenance(str, Enum):
    """Where a port's ceiling comes from.

    ``CALIBRATION_DERIVED`` is reserved for a ceiling read out of the mechanism
    the port wraps; a caller may not claim it for a value it declares.
    """

    CALIBRATION_DERIVED = "calibration_derived"
    FIRST_PARTY_MEASURED = "first_party_measured"
    VENDOR_NAMEPLATE = "vendor_nameplate"
    MODEL_CONFIGURATION = "model_configuration"


class GpuPortApplicability(str, Enum):
    """Whether a declared port is live, mirroring ``RnicStageApplicability``."""

    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"


#: capabilities that name a mechanism this repository actually prices
MECHANISM_CAPABILITIES = (
    GpuPortCapability.COPY_ENGINE_TRANSFER,
    GpuPortCapability.PEER_STORE_EGRESS,
    GpuPortCapability.PEER_PACKET_SERVICE,
)

#: capabilities with no mechanism behind them today; declaring one is rejected
TRANSPORT_CONTROL_CAPABILITIES = (
    GpuPortCapability.ECN_MARKING,
    GpuPortCapability.PRIORITY_FLOW_CONTROL,
    GpuPortCapability.CONGESTION_NOTIFICATION,
)

_ROLE_PROTOCOLS: dict[GpuPortRole, tuple[GpuPortProtocol, ...]] = {
    GpuPortRole.HOST_LINK: (GpuPortProtocol.PCIE, GpuPortProtocol.NVLINK_C2C),
    GpuPortRole.PEER_LINK: (
        GpuPortProtocol.NVLINK,
        GpuPortProtocol.PCIE,
        GpuPortProtocol.XGMI,
        GpuPortProtocol.UALINK,
    ),
}

#: Peer-link protocols that have no first-party measurement in this repository.
#: Vendor instantiation (COMP-35) permits them only when the port supplies an
#: explicit non-first-party declared ceiling carrying its own provenance and
#: non-empty validity window, and the enclosing device declares a matching
#: collective producer.
_VENDOR_DECLARATION_REQUIRED_PROTOCOLS: dict[GpuPortProtocol, tuple[str, str]] = {
    GpuPortProtocol.XGMI: ("xGMI", "an AMD cell"),
    GpuPortProtocol.UALINK: ("UALink", "a UALink cell"),
}

_COPY_DIRECTION_ROLE: dict[CopyDirection, GpuPortRole] = {
    CopyDirection.HOST_TO_DEVICE: GpuPortRole.HOST_LINK,
    CopyDirection.DEVICE_TO_HOST: GpuPortRole.HOST_LINK,
    CopyDirection.PEER_TO_PEER: GpuPortRole.PEER_LINK,
}

_COPY_DIRECTION_DIRECTIONS: dict[CopyDirection, tuple[GpuPortDirection, ...]] = {
    CopyDirection.HOST_TO_DEVICE: (
        GpuPortDirection.INGRESS,
        GpuPortDirection.BIDIRECTIONAL,
    ),
    CopyDirection.DEVICE_TO_HOST: (
        GpuPortDirection.EGRESS,
        GpuPortDirection.BIDIRECTIONAL,
    ),
    CopyDirection.PEER_TO_PEER: (
        GpuPortDirection.EGRESS,
        GpuPortDirection.BIDIRECTIONAL,
    ),
}


@dataclass(frozen=True, kw_only=True)
class GpuPortCeiling:
    """One port ceiling with the provenance and the confidence of its value.

    The ceiling is carried in the mechanism's own unit, bytes per cycle of the
    mechanism's clock, so that a port that reads a mechanism parameter carries
    exactly that parameter and no rounded conversion of it.
    :attr:`bytes_per_second` is the derived physical reading.
    ``bytes_per_cycle`` is normalized to ``float`` so one artifact column never
    mixes integer and floating-point renderings across rows.

    ``relative_uncertainty`` and ``created`` are what keep a declared ceiling
    honest downstream. A declared ceiling must state both: the confidence its
    rescoped estimates are allowed to claim, and the date the declaration was
    made (this library never reads the clock). A ceiling read out of the
    mechanism inherits the calibration's own values instead.
    """

    bytes_per_cycle: float
    clock_hz: int
    provenance: GpuPortCeilingProvenance
    source: str
    reference: str = ""
    relative_uncertainty: float | None = None
    created: str = ""
    validity_window: str = ""
    peer_store_latency_cycles: int | None = None

    def __post_init__(self) -> None:
        _require_positive_number("bytes_per_cycle", self.bytes_per_cycle)
        object.__setattr__(self, "bytes_per_cycle", float(self.bytes_per_cycle))
        _require_positive_int("clock_hz", self.clock_hz)
        _require_enum("provenance", self.provenance, GpuPortCeilingProvenance)
        _require_text("source", self.source)
        _require_optional_text("reference", self.reference)
        _require_optional_text("created", self.created)
        _require_optional_text("validity_window", self.validity_window)
        if self.relative_uncertainty is not None:
            _require_nonnegative_number("relative_uncertainty", self.relative_uncertainty)
        if self.peer_store_latency_cycles is not None:
            _require_nonnegative_int(
                "peer_store_latency_cycles", self.peer_store_latency_cycles
            )

    @property
    def bytes_per_second(self) -> float:
        return self.bytes_per_cycle * self.clock_hz


@dataclass(frozen=True, kw_only=True)
class GpuPortConfig:
    """One declared GPU port, versioned independently of the device config."""

    port_id: str
    protocol: GpuPortProtocol
    role: GpuPortRole
    direction: GpuPortDirection
    version: int = GPU_PORT_CONFIG_VERSION
    enabled: bool = True
    capabilities: tuple[GpuPortCapability, ...] = ()
    copy_engine_id: str | None = None
    copy_directions: tuple[CopyDirection, ...] = ()
    declared_ceiling: GpuPortCeiling | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "capabilities", tuple(self.capabilities))
        object.__setattr__(self, "copy_directions", tuple(self.copy_directions))
        if self.version != GPU_PORT_CONFIG_VERSION:
            raise ValueError(
                f"port config version {self.version!r} is not supported; "
                f"this build implements version {GPU_PORT_CONFIG_VERSION}"
            )
        _require_text("port_id", self.port_id)
        _require_enum("protocol", self.protocol, GpuPortProtocol)
        _require_enum("role", self.role, GpuPortRole)
        _require_enum("direction", self.direction, GpuPortDirection)
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a bool")
        for capability in self.capabilities:
            _require_enum("capability", capability, GpuPortCapability)
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError(f"port {self.port_id!r} declares a duplicate capability")
        for direction in self.copy_directions:
            _require_enum("copy direction", direction, CopyDirection)
        if len(set(self.copy_directions)) != len(self.copy_directions):
            raise ValueError(f"port {self.port_id!r} declares a duplicate copy direction")
        self._validate_protocol()
        self._validate_capabilities()
        self._validate_copy_directions()
        self._validate_declared_ceiling()

    def _validate_protocol(self) -> None:
        if self.protocol not in _ROLE_PROTOCOLS[self.role]:
            allowed = ", ".join(item.value for item in _ROLE_PROTOCOLS[self.role])
            raise ValueError(
                f"port {self.port_id!r} declares protocol {self.protocol.value!r} on "
                f"role {self.role.value!r}, which carries only: {allowed}"
            )
        vendor_req = _VENDOR_DECLARATION_REQUIRED_PROTOCOLS.get(self.protocol)
        if vendor_req is not None and self.enabled and self.declared_ceiling is None:
            label, blocked = vendor_req
            raise ValueError(
                f"port {self.port_id!r} declares the {label} protocol, which has "
                "no first-party or declared profile in this repository; vendor "
                f"port instantiation is COMP-35 and must supply a declared {label} "
                f"ceiling with its own provenance before {blocked} may run"
            )

    def _validate_capabilities(self) -> None:
        for capability in self.capabilities:
            if capability in TRANSPORT_CONTROL_CAPABILITIES:
                raise ValueError(
                    f"port {self.port_id!r} declares capability "
                    f"{capability.value!r}, which no GPU port can service today: "
                    "packet observation does not implement a transport control; "
                    "COMP-40 owns the remaining GPU protocol bindings"
                )
        if self.enabled and not any(
            capability in self.capabilities for capability in MECHANISM_CAPABILITIES
        ):
            declared = ", ".join(item.value for item in MECHANISM_CAPABILITIES)
            raise ValueError(
                f"enabled port {self.port_id!r} declares no mechanism capability; "
                f"one of these is required so the port is not silently inert: "
                f"{declared}"
            )
        if GpuPortCapability.PEER_STORE_EGRESS in self.capabilities and (
            self.role is not GpuPortRole.PEER_LINK
            or self.direction is not GpuPortDirection.EGRESS
        ):
            raise ValueError(
                f"port {self.port_id!r} claims the peer-store egress cursor, which "
                "belongs to an egress peer-link port"
            )
        if self.advertises(GpuPortCapability.PEER_PACKET_SERVICE):
            if (self.role is not GpuPortRole.PEER_LINK
                    or self.protocol is not GpuPortProtocol.NVLINK
                    or self.direction is not GpuPortDirection.BIDIRECTIONAL):
                raise ValueError("peer packet service requires a bidirectional NVLink peer port")
            if self.capabilities != (GpuPortCapability.PEER_PACKET_SERVICE,):
                raise ValueError("packet service and scalar port mechanisms have mutually exclusive authority")

    def _validate_copy_directions(self) -> None:
        carries_copy = GpuPortCapability.COPY_ENGINE_TRANSFER in self.capabilities
        if carries_copy and not self.copy_directions:
            raise ValueError(
                f"port {self.port_id!r} claims copy-engine transfers but names no "
                "copy direction"
            )
        if carries_copy and self.copy_engine_id is None:
            raise ValueError(
                f"port {self.port_id!r} claims copy-engine transfers but names no "
                "copy engine"
            )
        if not carries_copy and (self.copy_directions or self.copy_engine_id is not None):
            raise ValueError(
                f"port {self.port_id!r} names a copy engine or direction without "
                "declaring the copy-engine transfer capability"
            )
        if self.copy_engine_id is not None:
            _require_text("copy_engine_id", self.copy_engine_id)
        for direction in self.copy_directions:
            if direction is CopyDirection.DEVICE_TO_DEVICE:
                raise ValueError(
                    f"port {self.port_id!r} names the device-to-device copy "
                    "direction, which stays inside one GPU and crosses no port"
                )
            if _COPY_DIRECTION_ROLE[direction] is not self.role:
                raise ValueError(
                    f"port {self.port_id!r} on role {self.role.value!r} names copy "
                    f"direction {direction.value!r}, which belongs to role "
                    f"{_COPY_DIRECTION_ROLE[direction].value!r}"
                )
            if self.direction not in _COPY_DIRECTION_DIRECTIONS[direction]:
                allowed = ", ".join(
                    item.value for item in _COPY_DIRECTION_DIRECTIONS[direction]
                )
                raise ValueError(
                    f"port {self.port_id!r} declares direction "
                    f"{self.direction.value!r} but names copy direction "
                    f"{direction.value!r}, which is carried by: {allowed}"
                )

    def _validate_declared_ceiling(self) -> None:
        if self.declared_ceiling is None:
            return
        if not isinstance(self.declared_ceiling, GpuPortCeiling):
            raise TypeError("declared_ceiling must be a GpuPortCeiling or None")
        if not self.enabled:
            raise ValueError(
                f"disabled port {self.port_id!r} declares a ceiling; a disabled "
                "port keeps its interface with its parameters inert and never "
                "rescopes the mechanism it would have wrapped"
            )
        if GpuPortCapability.CEILING_OVERRIDE not in self.capabilities:
            raise ValueError(
                f"port {self.port_id!r} declares a ceiling without advertising the "
                f"{GpuPortCapability.CEILING_OVERRIDE.value!r} capability"
            )
        if self.declared_ceiling.provenance is GpuPortCeilingProvenance.CALIBRATION_DERIVED:
            raise ValueError(
                f"port {self.port_id!r} declares a ceiling claiming "
                "calibration-derived provenance, which is reserved for a value "
                "read out of the mechanism the port wraps"
            )
        if self.declared_ceiling.relative_uncertainty is None:
            raise ValueError(
                f"port {self.port_id!r} declares a ceiling without a relative "
                "uncertainty; a declared ceiling must state the confidence its "
                "rescoped estimates may claim rather than inherit the "
                "calibration's"
            )
        if not self.declared_ceiling.created:
            raise ValueError(
                f"port {self.port_id!r} declares a ceiling without a created "
                "date; the derived provenance must carry the date the "
                "declaration was made, and this library never reads the clock"
            )
        vendor_req = _VENDOR_DECLARATION_REQUIRED_PROTOCOLS.get(self.protocol)
        if vendor_req is not None:
            label, _ = vendor_req
            if (
                self.declared_ceiling.provenance
                is GpuPortCeilingProvenance.FIRST_PARTY_MEASURED
            ):
                raise ValueError(
                    f"port {self.port_id!r} claims first-party measured provenance "
                    f"on {label}, which has no first-party measurement in this "
                    "repository; declare vendor_nameplate or model_configuration "
                    "provenance with an explicit validity window"
                )
            if not self.declared_ceiling.validity_window.strip():
                raise ValueError(
                    f"port {self.port_id!r} declares a {label} ceiling without a "
                    "validity_window; COMP-35 requires an explicit validity window "
                    f"on every declared {label} profile"
                )

    def advertises(self, capability: GpuPortCapability) -> bool:
        _require_enum("capability", capability, GpuPortCapability)
        return capability in self.capabilities


_DEFAULT_CROSSBAR_CONFIG = XpuCrossbarConfig()


@dataclass(frozen=True, kw_only=True)
class GpuDeviceConfig:
    """One versioned GPU device composition entry point."""

    device_id: str
    version: int = GPU_DEVICE_CONFIG_VERSION
    ports: tuple[GpuPortConfig, ...] = ()
    crossbar: XpuCrossbarConfig = _DEFAULT_CROSSBAR_CONFIG
    collective_producer: GpuCollectiveProducer | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "ports", tuple(self.ports))
        if self.version != GPU_DEVICE_CONFIG_VERSION:
            raise ValueError(
                f"device config version {self.version!r} is not supported; "
                f"this build implements version {GPU_DEVICE_CONFIG_VERSION}"
            )
        _require_text("device_id", self.device_id)
        if any(not isinstance(port, GpuPortConfig) for port in self.ports):
            raise TypeError("ports must contain GpuPortConfig records")
        if not isinstance(self.crossbar, XpuCrossbarConfig):
            raise TypeError("crossbar must be an XpuCrossbarConfig")
        if self.collective_producer is not None:
            _require_enum(
                "collective_producer",
                self.collective_producer,
                GpuCollectiveProducer,
            )
        port_ids = [port.port_id for port in self.ports]
        if len(set(port_ids)) != len(port_ids):
            raise ValueError(f"device {self.device_id!r} declares a duplicate port ID")
        self._validate_collective_producer()
        self._validate_mechanism_authority()

    @property
    def resolved_collective_producer(self) -> GpuCollectiveProducer:
        return (
            self.collective_producer
            if self.collective_producer is not None
            else GpuCollectiveProducer.NCCL
        )

    def _validate_collective_producer(self) -> None:
        protocols = {port.protocol for port in self.ports}
        has_xgmi = GpuPortProtocol.XGMI in protocols
        has_ualink = GpuPortProtocol.UALINK in protocols
        has_nvidia_link = (
            GpuPortProtocol.NVLINK in protocols
            or GpuPortProtocol.NVLINK_C2C in protocols
        )
        if has_xgmi and has_nvidia_link:
            raise ValueError(
                f"device {self.device_id!r} mixes AMD xGMI and NVIDIA NVLink ports"
            )
        if has_xgmi and self.collective_producer is not GpuCollectiveProducer.RCCL:
            xgmi_ports = ", ".join(
                p.port_id for p in self.ports if p.protocol is GpuPortProtocol.XGMI
            )
            raise ValueError(
                f"device {self.device_id!r} declares AMD xGMI port(s) ({xgmi_ports}) "
                "and must set collective_producer=GpuCollectiveProducer.RCCL"
            )
        if has_nvidia_link and self.collective_producer is GpuCollectiveProducer.RCCL:
            raise ValueError(
                f"device {self.device_id!r} declares NVIDIA NVLink port(s) and "
                "cannot set collective_producer=GpuCollectiveProducer.RCCL"
            )
        if has_ualink and self.collective_producer is None:
            ualink_ports = ", ".join(
                p.port_id for p in self.ports if p.protocol is GpuPortProtocol.UALINK
            )
            raise ValueError(
                f"device {self.device_id!r} declares UALink port(s) ({ualink_ports}) "
                "and must explicitly declare collective_producer (NCCL or RCCL)"
            )

    def _validate_mechanism_authority(self) -> None:
        peer_ports = [port for port in self.ports if port.enabled and port.role is GpuPortRole.PEER_LINK]
        if any(port.advertises(GpuPortCapability.PEER_PACKET_SERVICE) for port in peer_ports) and len(peer_ports) != 1:
            raise ValueError("one GPU peer feed cannot have packet and other peer port authorities")
        claimed_copy: dict[tuple[str, CopyDirection], str] = {}
        peer_store_owner: str | None = None
        for port in self.ports:
            if not port.enabled:
                continue
            for direction in port.copy_directions:
                assert port.copy_engine_id is not None
                key = (port.copy_engine_id, direction)
                owner = claimed_copy.get(key)
                if owner is not None:
                    raise ValueError(
                        f"ports {owner!r} and {port.port_id!r} both claim copy "
                        f"direction {direction.value!r} of engine "
                        f"{port.copy_engine_id!r}; one mechanism has one port "
                        "authority"
                    )
                claimed_copy[key] = port.port_id
            if port.advertises(GpuPortCapability.PEER_STORE_EGRESS):
                if peer_store_owner is not None:
                    raise ValueError(
                        f"ports {peer_store_owner!r} and {port.port_id!r} both claim "
                        "the peer-store egress cursor; the GPU has one flat egress "
                        "cursor and it has one port authority"
                    )
                peer_store_owner = port.port_id

    def port(self, port_id: str) -> GpuPortConfig:
        for port in self.ports:
            if port.port_id == port_id:
                return port
        raise KeyError(f"device {self.device_id!r} declares no port {port_id!r}")


@dataclass(frozen=True, kw_only=True)
class GpuPort:
    """One resolved port: its declaration plus the ceiling it actually carries.

    ``ceiling`` is ``None`` exactly when the port is disabled, because a
    disabled port's parameters are inert.
    """

    config: GpuPortConfig
    applicability: GpuPortApplicability
    ceiling: GpuPortCeiling | None

    @property
    def port_id(self) -> str:
        return self.config.port_id

    @property
    def protocol(self) -> GpuPortProtocol:
        return self.config.protocol

    @property
    def role(self) -> GpuPortRole:
        return self.config.role

    @property
    def direction(self) -> GpuPortDirection:
        return self.config.direction

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def capabilities(self) -> tuple[GpuPortCapability, ...]:
        return self.config.capabilities

    @property
    def copy_engine_id(self) -> str | None:
        return self.config.copy_engine_id

    @property
    def copy_directions(self) -> tuple[CopyDirection, ...]:
        return self.config.copy_directions

    def advertises(self, capability: GpuPortCapability) -> bool:
        return self.config.advertises(capability)

    def require(self, capability: GpuPortCapability) -> None:
        """Reject a capability this port does not advertise."""

        _require_enum("capability", capability, GpuPortCapability)
        if self.applicability is GpuPortApplicability.NOT_APPLICABLE:
            raise ValueError(
                f"port {self.port_id!r} is disabled, so capability "
                f"{capability.value!r} is not applicable; a disabled port keeps "
                "its interface and rejects every request made of it"
            )
        if not self.advertises(capability):
            advertised = ", ".join(item.value for item in self.capabilities) or "none"
            raise ValueError(
                f"port {self.port_id!r} does not advertise capability "
                f"{capability.value!r}; it advertises: {advertised}"
            )


@dataclass(frozen=True, kw_only=True)
class GpuPortReport:
    """Read-only projection of one resolved port, for studies and artifacts."""

    device_implementation: str
    device_id: str
    architecture_profile_id: str
    port_id: str
    protocol: str
    role: str
    direction: str
    enabled: bool
    applicability: str
    capabilities: tuple[str, ...]
    copy_engine_id: str
    copy_directions: tuple[str, ...]
    ceiling_bytes_per_cycle: float | None
    ceiling_bytes_per_second: float | None
    ceiling_clock_hz: int | None
    ceiling_provenance: str
    ceiling_source: str
    ceiling_reference: str
    ceiling_relative_uncertainty: float | None
    ceiling_created: str
    architecture_relative_uncertainty: float


@dataclass(frozen=True, kw_only=True)
class GpuVendorPortReport:
    """Extended read-only port report carrying collective producer and validity window."""

    device_implementation: str
    device_id: str
    collective_producer: str
    architecture_profile_id: str
    port_id: str
    protocol: str
    role: str
    direction: str
    enabled: bool
    applicability: str
    capabilities: tuple[str, ...]
    copy_engine_id: str
    copy_directions: tuple[str, ...]
    ceiling_bytes_per_cycle: float | None
    ceiling_bytes_per_second: float | None
    ceiling_clock_hz: int | None
    ceiling_provenance: str
    ceiling_source: str
    ceiling_reference: str
    ceiling_relative_uncertainty: float | None
    ceiling_created: str
    ceiling_validity_window: str
    architecture_relative_uncertainty: float


class GpuDevice:
    """One composed GPU: an architecture profile plus its typed ports.

    Configuration-time rejection is the whole point of the constructor: a port
    that cannot be serviced, a capability with no mechanism, a mechanism with
    two port authorities and a disabled port asked to change a ceiling all fail
    here rather than at first use.
    """

    def __init__(
        self,
        config: GpuDeviceConfig,
        architecture: GpuArchitectureProfile,
    ) -> None:
        if not isinstance(config, GpuDeviceConfig):
            raise TypeError("config must be a GpuDeviceConfig")
        if not isinstance(architecture, GpuArchitectureProfile):
            raise TypeError("architecture must be a GpuArchitectureProfile")
        self.config = config
        self.base_architecture = architecture
        self.collective_producer = config.resolved_collective_producer
        self._ports = tuple(self._resolve(port) for port in config.ports)
        self._ports_by_id = {port.port_id: port for port in self._ports}
        self.architecture = self._effective_architecture()
        (
            self.crossbar,
            self._hbm_lane_id,
            self._peer_store_lane_id,
            self._peer_store_port_id,
            self._copy_lanes_by_engine,
        ) = self._build_crossbar()

    @property
    def device_id(self) -> str:
        return self.config.device_id

    @property
    def ports(self) -> tuple[GpuPort, ...]:
        return self._ports

    def port(self, port_id: str) -> GpuPort:
        try:
            return self._ports_by_id[port_id]
        except KeyError:
            raise KeyError(
                f"device {self.device_id!r} declares no port {port_id!r}"
            ) from None

    def require_capability(
        self,
        port_id: str,
        capability: GpuPortCapability,
    ) -> GpuPort:
        """Return the port only if it advertises ``capability``."""

        port = self.port(port_id)
        port.require(capability)
        return port

    def sm_scheduler_model(self) -> SmSchedulerModel:
        """Return the kernel replay over this device's effective architecture."""

        return SmSchedulerModel(
            self.architecture,
            crossbar=self.crossbar,
            hbm_lane_id=self._hbm_lane_id,
            peer_store_lane_id=self._peer_store_lane_id,
            peer_store_port_id=self._peer_store_port_id,
        )

    def copy_engine_service(self, engine_id: str) -> CopyEngineServiceModel:
        """Return the copy service over this device's effective architecture.

        A copy engine reachable only through a disabled port stays usable: the
        mechanism is authoritative and disabling a port removes a declaration,
        not a mechanism.
        """

        return CopyEngineServiceModel(
            self.architecture,
            engine_id,
            crossbar=self.crossbar,
            copy_lanes=self._copy_lanes_by_engine.get(engine_id),
        )

    def _build_crossbar(
        self,
    ) -> tuple[
        XpuStreamingCrossbar,
        str,
        str,
        str,
        dict[str, dict[CopyDirection, tuple[str, str, str]]],
    ]:
        sched_ep = XpuSubsystemEndpoint(
            kind=XpuSubsystemKind.HARDWARE_SCHEDULER,
            instance_id="sm_scheduler",
        )
        hbm_ep = XpuSubsystemEndpoint(
            kind=XpuSubsystemKind.HBM,
            instance_id="hbm0",
        )
        endpoints: dict[str, XpuSubsystemEndpoint] = {
            sched_ep.endpoint_id: sched_ep,
            hbm_ep.endpoint_id: hbm_ep,
        }
        lanes: list[tuple[XpuSubsystemEndpoint, XpuSubsystemEndpoint]] = [
            (sched_ep, hbm_ep),
        ]
        seen_lanes: set[tuple[str, str]] = {(sched_ep.endpoint_id, hbm_ep.endpoint_id)}

        def add_ep(ep: XpuSubsystemEndpoint) -> XpuSubsystemEndpoint:
            endpoints.setdefault(ep.endpoint_id, ep)
            return endpoints[ep.endpoint_id]

        def add_lane(
            src: XpuSubsystemEndpoint,
            dst: XpuSubsystemEndpoint,
        ) -> str:
            key = (src.endpoint_id, dst.endpoint_id)
            if key not in seen_lanes:
                seen_lanes.add(key)
                lanes.append((src, dst))
            return f"{src.endpoint_id}->{dst.endpoint_id}"

        port_eps: dict[str, XpuSubsystemEndpoint] = {}
        peer_store_ep: XpuSubsystemEndpoint | None = None
        peer_store_port_id = "peer-store-default"
        copy_port_by_key: dict[tuple[str, CopyDirection], tuple[XpuSubsystemEndpoint, str]] = {}
        for port in self._ports:
            sub_kind = (
                XpuSubsystemKind.PCIE_HOST_PORT
                if port.role is GpuPortRole.HOST_LINK
                else XpuSubsystemKind.SCALE_UP_PORT
            )
            ep = add_ep(XpuSubsystemEndpoint(kind=sub_kind, instance_id=port.port_id))
            port_eps[port.port_id] = ep
            if port.advertises(GpuPortCapability.PEER_STORE_EGRESS) and (
                peer_store_ep is None or port.enabled
            ):
                peer_store_ep = ep
                peer_store_port_id = port.port_id
            if port.copy_engine_id is not None:
                for direction in port.copy_directions:
                    key = (port.copy_engine_id, direction)
                    if key not in copy_port_by_key or port.enabled:
                        copy_port_by_key[key] = (ep, port.port_id)

        if peer_store_ep is None and self.architecture.calibration.nvlink is not None:
            peer_store_ep = add_ep(
                XpuSubsystemEndpoint(
                    kind=XpuSubsystemKind.SCALE_UP_PORT,
                    instance_id=peer_store_port_id,
                )
            )
        peer_store_lane_id = (
            add_lane(sched_ep, peer_store_ep) if peer_store_ep is not None else ""
        )

        copy_lanes_by_engine: dict[
            str, dict[CopyDirection, tuple[str, str, str]]
        ] = {}
        for engine in self.architecture.copy_engines:
            ce_ep = add_ep(
                XpuSubsystemEndpoint(
                    kind=XpuSubsystemKind.COPY_ENGINE,
                    instance_id=engine.engine_id,
                )
            )
            add_lane(sched_ep, ce_ep)
            engine_map: dict[CopyDirection, tuple[str, str, str]] = {}
            for direction in engine.directions:
                if direction is CopyDirection.DEVICE_TO_DEVICE:
                    in_lane = add_lane(hbm_ep, ce_ep)
                    out_lane = add_lane(ce_ep, hbm_ep)
                    engine_map[direction] = (in_lane, out_lane, "")
                elif direction is CopyDirection.HOST_TO_DEVICE:
                    if (engine.engine_id, direction) in copy_port_by_key:
                        p_ep, p_id = copy_port_by_key[(engine.engine_id, direction)]
                    else:
                        p_id = f"host-ingress-{engine.engine_id}"
                        p_ep = add_ep(
                            XpuSubsystemEndpoint(
                                kind=XpuSubsystemKind.PCIE_HOST_PORT,
                                instance_id=p_id,
                            )
                        )
                    in_lane = add_lane(p_ep, ce_ep)
                    out_lane = add_lane(ce_ep, hbm_ep)
                    engine_map[direction] = (in_lane, out_lane, p_id)
                elif direction is CopyDirection.DEVICE_TO_HOST:
                    if (engine.engine_id, direction) in copy_port_by_key:
                        p_ep, p_id = copy_port_by_key[(engine.engine_id, direction)]
                    else:
                        p_id = f"host-egress-{engine.engine_id}"
                        p_ep = add_ep(
                            XpuSubsystemEndpoint(
                                kind=XpuSubsystemKind.PCIE_HOST_PORT,
                                instance_id=p_id,
                            )
                        )
                    in_lane = add_lane(hbm_ep, ce_ep)
                    out_lane = add_lane(ce_ep, p_ep)
                    engine_map[direction] = (in_lane, out_lane, p_id)
                elif direction is CopyDirection.PEER_TO_PEER:
                    if (engine.engine_id, direction) in copy_port_by_key:
                        p_ep, p_id = copy_port_by_key[(engine.engine_id, direction)]
                    else:
                        p_id = f"peer-copy-{engine.engine_id}"
                        p_ep = add_ep(
                            XpuSubsystemEndpoint(
                                kind=XpuSubsystemKind.SCALE_UP_PORT,
                                instance_id=p_id,
                            )
                        )
                    in_lane = add_lane(hbm_ep, ce_ep)
                    out_lane = add_lane(ce_ep, p_ep)
                    engine_map[direction] = (in_lane, out_lane, p_id)
            copy_lanes_by_engine[engine.engine_id] = engine_map

        crossbar = XpuStreamingCrossbar(
            device_id=self.device_id,
            config=self.config.crossbar,
            endpoints=tuple(endpoints.values()),
            lanes=tuple(lanes),
            default_clock_hz=self.architecture.clock_hz,
        )
        return (
            crossbar,
            f"{sched_ep.endpoint_id}->{hbm_ep.endpoint_id}",
            peer_store_lane_id,
            peer_store_port_id,
            copy_lanes_by_engine,
        )

    def port_reports(self) -> tuple[GpuPortReport, ...]:
        return tuple(
            GpuPortReport(
                device_implementation=GPU_DEVICE_IMPLEMENTATION,
                device_id=self.device_id,
                architecture_profile_id=self.architecture.profile_id,
                port_id=port.port_id,
                protocol=port.protocol.value,
                role=port.role.value,
                direction=port.direction.value,
                enabled=port.enabled,
                applicability=port.applicability.value,
                capabilities=tuple(item.value for item in port.capabilities),
                copy_engine_id=port.copy_engine_id or "",
                copy_directions=tuple(item.value for item in port.copy_directions),
                ceiling_bytes_per_cycle=(
                    None if port.ceiling is None else port.ceiling.bytes_per_cycle
                ),
                ceiling_bytes_per_second=(
                    None if port.ceiling is None else port.ceiling.bytes_per_second
                ),
                ceiling_clock_hz=(
                    None if port.ceiling is None else port.ceiling.clock_hz
                ),
                ceiling_provenance=(
                    "" if port.ceiling is None else port.ceiling.provenance.value
                ),
                ceiling_source=("" if port.ceiling is None else port.ceiling.source),
                ceiling_reference=(
                    "" if port.ceiling is None else port.ceiling.reference
                ),
                ceiling_relative_uncertainty=(
                    None if port.ceiling is None else port.ceiling.relative_uncertainty
                ),
                ceiling_created=("" if port.ceiling is None else port.ceiling.created),
                architecture_relative_uncertainty=(
                    self.architecture.calibration.relative_uncertainty
                ),
            )
            for port in self._ports
        )

    def vendor_port_reports(self) -> tuple[GpuVendorPortReport, ...]:
        return tuple(
            GpuVendorPortReport(
                device_implementation=GPU_DEVICE_IMPLEMENTATION,
                device_id=self.device_id,
                collective_producer=self.collective_producer.value,
                architecture_profile_id=self.architecture.profile_id,
                port_id=port.port_id,
                protocol=port.protocol.value,
                role=port.role.value,
                direction=port.direction.value,
                enabled=port.enabled,
                applicability=port.applicability.value,
                capabilities=tuple(item.value for item in port.capabilities),
                copy_engine_id=port.copy_engine_id or "",
                copy_directions=tuple(item.value for item in port.copy_directions),
                ceiling_bytes_per_cycle=(
                    None if port.ceiling is None else port.ceiling.bytes_per_cycle
                ),
                ceiling_bytes_per_second=(
                    None if port.ceiling is None else port.ceiling.bytes_per_second
                ),
                ceiling_clock_hz=(
                    None if port.ceiling is None else port.ceiling.clock_hz
                ),
                ceiling_provenance=(
                    "" if port.ceiling is None else port.ceiling.provenance.value
                ),
                ceiling_source=("" if port.ceiling is None else port.ceiling.source),
                ceiling_reference=(
                    "" if port.ceiling is None else port.ceiling.reference
                ),
                ceiling_relative_uncertainty=(
                    None if port.ceiling is None else port.ceiling.relative_uncertainty
                ),
                ceiling_created=("" if port.ceiling is None else port.ceiling.created),
                ceiling_validity_window=(
                    "" if port.ceiling is None else port.ceiling.validity_window
                ),
                architecture_relative_uncertainty=(
                    self.architecture.calibration.relative_uncertainty
                ),
            )
            for port in self._ports
        )

    def _resolve(self, config: GpuPortConfig) -> GpuPort:
        if config.advertises(GpuPortCapability.PEER_PACKET_SERVICE):
            raise ValueError("peer packet ports require GpuPeerPacketSession with explicit physical attachments")
        # Mechanism binding is validated for a disabled port too: a declaration
        # that names an engine or a cursor the architecture does not have is a
        # configuration error whether or not the port is live, exactly as a
        # disabled RNIC module still hard-fails on a mismatched sub-config.
        mechanism = self._mechanism_ceiling(config)
        if not config.enabled:
            return GpuPort(
                config=config,
                applicability=GpuPortApplicability.NOT_APPLICABLE,
                ceiling=None,
            )
        declared = config.declared_ceiling
        if declared is None:
            return GpuPort(
                config=config,
                applicability=GpuPortApplicability.APPLICABLE,
                ceiling=mechanism,
            )
        assert mechanism is not None
        if declared.clock_hz != mechanism.clock_hz:
            raise ValueError(
                f"port {config.port_id!r} declares a ceiling on a "
                f"{declared.clock_hz} Hz clock while the mechanism it wraps runs "
                f"at {mechanism.clock_hz} Hz"
            )
        return GpuPort(
            config=config,
            applicability=GpuPortApplicability.APPLICABLE,
            ceiling=declared,
        )

    def _mechanism_ceiling(self, config: GpuPortConfig) -> GpuPortCeiling | None:
        """Return the ceiling the wrapped mechanism already carries.

        Rejects the port when the mechanism does not exist, when it does not
        declare a named direction, or when the directions one port carries
        disagree on their ceiling. The last case is the asymmetric host link:
        one port may not average two measured directions into one rate.
        """

        calibration = self.base_architecture.calibration
        values: list[tuple[str, float, int]] = []
        if config.advertises(GpuPortCapability.PEER_STORE_EGRESS):
            if config.protocol in _VENDOR_DECLARATION_REQUIRED_PROTOCOLS:
                if config.enabled:
                    assert config.declared_ceiling is not None
                    if (
                        calibration.nvlink is None
                        and config.declared_ceiling.peer_store_latency_cycles is None
                    ):
                        raise ValueError(
                            f"port {config.port_id!r} claims the peer-store egress "
                            f"cursor on calibration {calibration.calibration_id!r} "
                            "with no base peer-store profile and omits "
                            "peer_store_latency_cycles on its declared ceiling"
                        )
                    values.append(
                        (
                            "vendor peer-store egress slot",
                            config.declared_ceiling.bytes_per_cycle,
                            calibration.core_clock_hz,
                        )
                    )
            else:
                if calibration.nvlink is None:
                    raise ValueError(
                        f"port {config.port_id!r} claims the peer-store egress cursor "
                        f"but calibration {calibration.calibration_id!r} declares no "
                        "NVLink profile; a port with no measured or declared profile "
                        "fails closed"
                    )
                values.append(
                    (
                        "nvlink egress cursor",
                        calibration.nvlink.bandwidth_bytes_per_cycle,
                        calibration.core_clock_hz,
                    )
                )
        if config.advertises(GpuPortCapability.COPY_ENGINE_TRANSFER):
            engine = self._copy_engine(config)
            self._require_complete_bidirectional(config, engine)
            for direction in config.copy_directions:
                if direction not in engine.directions:
                    declared = ", ".join(item.value for item in engine.directions)
                    raise ValueError(
                        f"port {config.port_id!r} names copy direction "
                        f"{direction.value!r}, which copy engine "
                        f"{engine.engine_id!r} does not declare; it declares: "
                        f"{declared}"
                    )
                service = engine.service(direction)
                values.append(
                    (
                        f"copy engine {engine.engine_id} {direction.value}",
                        service.bandwidth_bytes_per_cycle,
                        engine.clock_hz,
                    )
                )
        if not values:
            return None
        bandwidths = {value for _, value, _ in values}
        clocks = {clock for _, _, clock in values}
        if len(bandwidths) != 1 or len(clocks) != 1:
            detail = "; ".join(
                f"{name} at {value:g} bytes per cycle of {clock} Hz"
                for name, value, clock in values
            )
            raise ValueError(
                f"port {config.port_id!r} carries mechanisms whose ceilings "
                f"disagree, so the port has no single ceiling: {detail}. Declare "
                "one port per direction instead of averaging two measured rates"
            )
        return GpuPortCeiling(
            bytes_per_cycle=values[0][1],
            clock_hz=values[0][2],
            provenance=GpuPortCeilingProvenance.CALIBRATION_DERIVED,
            source=(
                f"{self.base_architecture.profile_id}/{calibration.calibration_id}"
            ),
            # a ceiling read out of the mechanism inherits the mechanism's own
            # confidence and date; it makes no claim of its own
            relative_uncertainty=calibration.relative_uncertainty,
            created=calibration.provenance.created,
        )

    def _require_complete_bidirectional(
        self,
        config: GpuPortConfig,
        engine: CopyEngineProfile,
    ) -> None:
        """Reject a bidirectional port that carries only part of its own link.

        A bidirectional declaration says both directions cross this port, so its
        single published ceiling governs both. A port that advertises both
        directions and names one leaves the other governed by a ceiling nobody
        published, which is the silent rescoping the disabled-port rule already
        forbids. Declare one port per direction instead.
        """

        if config.direction is not GpuPortDirection.BIDIRECTIONAL:
            return
        expected = tuple(
            direction
            for direction in engine.directions
            if _COPY_DIRECTION_ROLE.get(direction) is config.role
        )
        missing = tuple(
            direction for direction in expected if direction not in config.copy_directions
        )
        if missing:
            missing_text = ", ".join(item.value for item in missing)
            expected_text = ", ".join(item.value for item in expected)
            raise ValueError(
                f"bidirectional port {config.port_id!r} does not name every copy "
                f"direction its engine carries on role {config.role.value!r}; it "
                f"omits {missing_text} out of {expected_text}. A bidirectional "
                "port publishes one ceiling for both directions, so either name "
                "them all or declare one port per direction"
            )

    def _copy_engine(self, config: GpuPortConfig) -> CopyEngineProfile:
        assert config.copy_engine_id is not None
        try:
            return self.base_architecture.copy_engine(config.copy_engine_id)
        except KeyError:
            declared = (
                ", ".join(
                    engine.engine_id for engine in self.base_architecture.copy_engines
                )
                or "none"
            )
            raise ValueError(
                f"port {config.port_id!r} names copy engine "
                f"{config.copy_engine_id!r}, which architecture "
                f"{self.base_architecture.profile_id!r} does not declare; it "
                f"declares: {declared}"
            ) from None

    def _effective_architecture(self) -> GpuArchitectureProfile:
        overrides = tuple(
            port
            for port in sorted(self._ports, key=lambda item: item.port_id)
            if port.applicability is GpuPortApplicability.APPLICABLE
            and port.config.declared_ceiling is not None
        )
        if not overrides:
            # Object identity, not equality: a port that carries the current
            # effective parameters must reproduce every accepted artifact byte
            # for byte, and identity is what makes that exact.
            return self.base_architecture
        architecture = self.base_architecture
        calibration = architecture.calibration
        nvlink = calibration.nvlink
        engines = {engine.engine_id: engine for engine in calibration.copy_engines}
        suffix_parts: list[str] = []
        uncertainty = calibration.relative_uncertainty
        created = calibration.provenance.created
        references = list(calibration.provenance.references)
        for port in overrides:
            ceiling = port.ceiling
            assert ceiling is not None
            # repr, not format spec 'g': repr round-trips every float, so two
            # rescopes that differ in the seventh significant digit cannot
            # collide on one derived profile identity.
            suffix_parts.append(f"{port.port_id}@{ceiling.bytes_per_cycle!r}bpc")
            uncertainty = _rescoped_uncertainty(port, uncertainty)
            assert ceiling.created
            created = max(created, ceiling.created)
            if ceiling.reference and ceiling.reference not in references:
                references.append(ceiling.reference)
            if port.advertises(GpuPortCapability.PEER_STORE_EGRESS):
                if nvlink is None:
                    assert ceiling.peer_store_latency_cycles is not None
                    nvlink = NvlinkProfile(
                        latency_cycles=ceiling.peer_store_latency_cycles,
                        bandwidth_bytes_per_cycle=ceiling.bytes_per_cycle,
                    )
                else:
                    latency = (
                        nvlink.latency_cycles
                        if ceiling.peer_store_latency_cycles is None
                        else ceiling.peer_store_latency_cycles
                    )
                    nvlink = replace(
                        nvlink,
                        latency_cycles=latency,
                        bandwidth_bytes_per_cycle=ceiling.bytes_per_cycle,
                    )
            if port.advertises(GpuPortCapability.COPY_ENGINE_TRANSFER):
                assert port.copy_engine_id is not None
                engine = engines[port.copy_engine_id]
                engines[port.copy_engine_id] = replace(
                    engine,
                    direction_profiles=tuple(
                        replace(
                            profile,
                            bandwidth_bytes_per_cycle=ceiling.bytes_per_cycle,
                        )
                        if profile.direction in port.copy_directions
                        else profile
                        for profile in engine.direction_profiles
                    ),
                )
        suffix = "+" + "+".join(suffix_parts)
        provenance = replace(
            calibration.provenance,
            source=(
                f"{calibration.provenance.source} (rescoped by "
                f"{GPU_DEVICE_IMPLEMENTATION} port ceiling declaration)"
            ),
            created=created,
            references=tuple(references),
        )
        profile_id = f"{architecture.profile_id}{suffix}"
        derived_calibration = replace(
            calibration,
            calibration_id=f"{calibration.calibration_id}{suffix}",
            target_architecture_profile_id=profile_id,
            provenance=provenance,
            relative_uncertainty=uncertainty,
            nvlink=nvlink,
            copy_engines=tuple(
                engines[engine.engine_id] for engine in calibration.copy_engines
            ),
        )
        return replace(
            architecture,
            profile_id=profile_id,
            calibration=derived_calibration,
        )


def default_gpu_device_config(
    architecture: GpuArchitectureProfile,
    *,
    device_id: str | None = None,
    host_protocol: GpuPortProtocol = GpuPortProtocol.PCIE,
    peer_protocol: GpuPortProtocol = GpuPortProtocol.NVLINK,
    capabilities: Iterable[GpuPortCapability] = (),
) -> GpuDeviceConfig:
    """Return the port set an architecture's own mechanisms already imply.

    One port per mechanism the calibration declares, each reading its ceiling
    out of that mechanism: the host link is split into one ingress and one
    egress port because the measured host link is not symmetric everywhere, the
    peer copy direction gets its own egress port, and the SM-store egress
    cursor gets one. ``device_to_device`` copies stay inside one GPU and cross
    no port, so no port is created for them. ``capabilities`` adds capabilities
    to every created port, which is how a study opts into
    ``CEILING_OVERRIDE``.
    """

    if not isinstance(architecture, GpuArchitectureProfile):
        raise TypeError("architecture must be a GpuArchitectureProfile")
    extra = tuple(capabilities)
    for capability in extra:
        _require_enum("capability", capability, GpuPortCapability)
    calibration = architecture.calibration
    ports: list[GpuPortConfig] = []
    host_spec = (
        (CopyDirection.HOST_TO_DEVICE, GpuPortDirection.INGRESS, "ingress"),
        (CopyDirection.DEVICE_TO_HOST, GpuPortDirection.EGRESS, "egress"),
    )
    for engine in calibration.copy_engines:
        for copy_direction, port_direction, label in host_spec:
            if copy_direction in engine.directions:
                ports.append(
                    GpuPortConfig(
                        port_id=f"{host_protocol.value}-host-{label}-{engine.engine_id}",
                        protocol=host_protocol,
                        role=GpuPortRole.HOST_LINK,
                        direction=port_direction,
                        capabilities=(
                            GpuPortCapability.COPY_ENGINE_TRANSFER,
                            *extra,
                        ),
                        copy_engine_id=engine.engine_id,
                        copy_directions=(copy_direction,),
                    )
                )
        if CopyDirection.PEER_TO_PEER in engine.directions:
            ports.append(
                GpuPortConfig(
                    port_id=f"{peer_protocol.value}-peer-copy-{engine.engine_id}",
                    protocol=peer_protocol,
                    role=GpuPortRole.PEER_LINK,
                    direction=GpuPortDirection.EGRESS,
                    capabilities=(GpuPortCapability.COPY_ENGINE_TRANSFER, *extra),
                    copy_engine_id=engine.engine_id,
                    copy_directions=(CopyDirection.PEER_TO_PEER,),
                )
            )
    if calibration.nvlink is not None:
        ports.append(
            GpuPortConfig(
                port_id=f"{peer_protocol.value}-peer-store",
                protocol=peer_protocol,
                role=GpuPortRole.PEER_LINK,
                direction=GpuPortDirection.EGRESS,
                capabilities=(GpuPortCapability.PEER_STORE_EGRESS, *extra),
            )
        )
    return GpuDeviceConfig(
        device_id=device_id or f"{architecture.profile_id}-device",
        ports=tuple(ports),
    )


def _rescoped_uncertainty(port: GpuPort, current: float) -> float:
    """Return the uncertainty a rescoped calibration is allowed to claim.

    The rule has one job: an estimate built on a declared ceiling must never
    claim the confidence the calibration earned by measurement. A measured port
    ceiling widens the calibration's uncertainty to the looser of the two. An
    unmeasured one (a vendor nameplate or a study's own configuration) must
    widen it strictly whenever the calibration claims any confidence at all, and
    may match it only on a calibration that already claims none, which is what a
    synthetic mechanism fixture declares.
    """

    ceiling = port.ceiling
    assert ceiling is not None
    assert ceiling.relative_uncertainty is not None
    declared = ceiling.relative_uncertainty
    if (
        ceiling.provenance is not GpuPortCeilingProvenance.FIRST_PARTY_MEASURED
        and current > 0.0
        and declared <= current
    ):
        raise ValueError(
            f"port {port.port_id!r} declares an unmeasured ceiling with relative "
            f"uncertainty {declared!r} on a calibration claiming {current!r}; an "
            f"unmeasured rescope must publish a strictly wider uncertainty than "
            "the calibration it replaces a parameter of"
        )
    return max(current, declared)


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_optional_text(name: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")


def _require_enum(name: str, value: object, enum_type: type[Enum]) -> None:
    if not isinstance(value, enum_type):
        raise TypeError(f"{name} must be a {enum_type.__name__}")


def _require_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _require_nonnegative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_positive_number(name: str, value: object) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number")


def _require_nonnegative_number(name: str, value: object) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a non-negative finite number")


def declared_xgmi_ceiling(
    *,
    signaling_gbps_per_lane: float,
    lanes_per_link: int,
    peer_links: int,
    clock_hz: int,
    source: str,
    validity_window: str,
    relative_uncertainty: float,
    created: str,
    provenance: GpuPortCeilingProvenance = GpuPortCeilingProvenance.VENDOR_NAMEPLATE,
    reference: str = "",
    directions: int = 1,
    peer_store_latency_cycles: int | None = None,
) -> GpuPortCeiling:
    """Build a unidirectional AMD xGMI / Infinity Fabric declared port ceiling.

    AMD spec tables report bidirectional sums (`directions = 2`). A port ceiling
    prices one direction of transfer, so passing `directions != 1` fails closed.
    """

    _require_positive_number("signaling_gbps_per_lane", signaling_gbps_per_lane)
    _require_positive_int("lanes_per_link", lanes_per_link)
    _require_positive_int("peer_links", peer_links)
    _require_positive_int("clock_hz", clock_hz)
    if isinstance(directions, bool) or not isinstance(directions, int):
        raise TypeError("directions must be an integer")
    if directions != 1:
        raise ValueError(
            f"xGMI ceiling directions must be 1 (unidirectional payload rate), "
            f"got {directions}; AMD spec-sheet bidirectional sums (directions=2) "
            "overstate one-way serialization bandwidth by 2x"
        )
    if provenance in (
        GpuPortCeilingProvenance.CALIBRATION_DERIVED,
        GpuPortCeilingProvenance.FIRST_PARTY_MEASURED,
    ):
        raise ValueError(
            f"declared xGMI ceiling cannot claim {provenance.value!r} provenance "
            "without a first-party AMD measurement in this repository"
        )
    if not isinstance(validity_window, str) or not validity_window.strip():
        raise ValueError(
            "declared xGMI ceiling requires a non-empty validity_window"
        )
    unidirectional_bps = (
        float(signaling_gbps_per_lane) * 1_000_000_000.0 * lanes_per_link * peer_links
    ) / 8.0
    return GpuPortCeiling(
        bytes_per_cycle=unidirectional_bps / clock_hz,
        clock_hz=clock_hz,
        provenance=provenance,
        source=source,
        reference=reference,
        relative_uncertainty=relative_uncertainty,
        created=created,
        validity_window=validity_window,
        peer_store_latency_cycles=peer_store_latency_cycles,
    )


def declared_ualink_ceiling(
    *,
    data_rate_gtps_per_lane: float,
    lanes: int,
    clock_hz: int,
    source: str,
    validity_window: str,
    relative_uncertainty: float,
    created: str,
    provenance: GpuPortCeilingProvenance = GpuPortCeilingProvenance.VENDOR_NAMEPLATE,
    reference: str = "",
    directions: int = 1,
    peer_store_latency_cycles: int | None = None,
) -> GpuPortCeiling:
    """Build a unidirectional UALink declared port ceiling from payload data rate.

    UALink 200G 1.0 carries a 200.0 GT/s payload data rate over a 212.5 GT/s
    layer-1/FEC signalling rate. Passing the 212.5 GT/s raw signalling rate as a
    payload data rate fails closed instead of overstating payload bandwidth by
    6.25 percent.
    """

    _require_positive_number("data_rate_gtps_per_lane", data_rate_gtps_per_lane)
    _require_positive_int("lanes", lanes)
    _require_positive_int("clock_hz", clock_hz)
    if isinstance(directions, bool) or not isinstance(directions, int):
        raise TypeError("directions must be an integer")
    if directions != 1:
        raise ValueError(
            f"UALink ceiling directions must be 1 (unidirectional payload rate), "
            f"got {directions}"
        )
    if math.isclose(
        float(data_rate_gtps_per_lane),
        UALINK_1_0_SIGNALING_GTPS,
        rel_tol=1e-6,
        abs_tol=1e-9,
    ):
        raise ValueError(
            f"UALink data_rate_gtps_per_lane={data_rate_gtps_per_lane!r} is the "
            f"UALink 200G 1.0 raw layer-1/FEC signalling rate "
            f"({UALINK_1_0_SIGNALING_GTPS} GT/s); pass the {UALINK_1_0_DATA_GTPS} "
            "GT/s payload data rate so signalling overhead is not priced as payload"
        )
    if provenance in (
        GpuPortCeilingProvenance.CALIBRATION_DERIVED,
        GpuPortCeilingProvenance.FIRST_PARTY_MEASURED,
    ):
        raise ValueError(
            f"declared UALink ceiling cannot claim {provenance.value!r} provenance "
            "without a first-party UALink measurement in this repository"
        )
    if not isinstance(validity_window, str) or not validity_window.strip():
        raise ValueError(
            "declared UALink ceiling requires a non-empty validity_window"
        )
    unidirectional_bps = (
        float(data_rate_gtps_per_lane) * 1_000_000_000.0 * lanes
    ) / 8.0
    return GpuPortCeiling(
        bytes_per_cycle=unidirectional_bps / clock_hz,
        clock_hz=clock_hz,
        provenance=provenance,
        source=source,
        reference=reference,
        relative_uncertainty=relative_uncertainty,
        created=created,
        validity_window=validity_window,
        peer_store_latency_cycles=peer_store_latency_cycles,
    )


def vendor_peer_gpu_device_config(
    architecture: GpuArchitectureProfile,
    *,
    peer_protocol: GpuPortProtocol,
    collective_producer: GpuCollectiveProducer,
    peer_store_ceiling: GpuPortCeiling | None = None,
    peer_copy_ceiling: GpuPortCeiling | None = None,
    device_id: str | None = None,
    host_protocol: GpuPortProtocol = GpuPortProtocol.PCIE,
    include_peer_store: bool | None = None,
) -> GpuDeviceConfig:
    """Compose a GPU device with PCIe host ports and declared xGMI or UALink peer ports."""

    if not isinstance(architecture, GpuArchitectureProfile):
        raise TypeError("architecture must be a GpuArchitectureProfile")
    _require_enum("peer_protocol", peer_protocol, GpuPortProtocol)
    _require_enum(
        "collective_producer", collective_producer, GpuCollectiveProducer
    )
    if peer_protocol not in _VENDOR_DECLARATION_REQUIRED_PROTOCOLS:
        raise ValueError(
            f"vendor_peer_gpu_device_config expects an xGMI or UALink peer_protocol, "
            f"got {peer_protocol.value!r}"
        )
    calibration = architecture.calibration
    ports: list[GpuPortConfig] = []
    host_spec = (
        (CopyDirection.HOST_TO_DEVICE, GpuPortDirection.INGRESS, "ingress"),
        (CopyDirection.DEVICE_TO_HOST, GpuPortDirection.EGRESS, "egress"),
    )
    for engine in calibration.copy_engines:
        for copy_direction, port_direction, label in host_spec:
            if copy_direction in engine.directions:
                ports.append(
                    GpuPortConfig(
                        port_id=f"{host_protocol.value}-host-{label}-{engine.engine_id}",
                        protocol=host_protocol,
                        role=GpuPortRole.HOST_LINK,
                        direction=port_direction,
                        capabilities=(GpuPortCapability.COPY_ENGINE_TRANSFER,),
                        copy_engine_id=engine.engine_id,
                        copy_directions=(copy_direction,),
                    )
                )
        if CopyDirection.PEER_TO_PEER in engine.directions:
            ports.append(
                GpuPortConfig(
                    port_id=f"{peer_protocol.value}-peer-copy-{engine.engine_id}",
                    protocol=peer_protocol,
                    role=GpuPortRole.PEER_LINK,
                    direction=GpuPortDirection.EGRESS,
                    capabilities=(
                        GpuPortCapability.COPY_ENGINE_TRANSFER,
                        GpuPortCapability.CEILING_OVERRIDE,
                    ),
                    copy_engine_id=engine.engine_id,
                    copy_directions=(CopyDirection.PEER_TO_PEER,),
                    declared_ceiling=peer_copy_ceiling,
                )
            )
    want_peer_store = (
        (calibration.nvlink is not None or peer_store_ceiling is not None)
        if include_peer_store is None
        else bool(include_peer_store)
    )
    if want_peer_store:
        ports.append(
            GpuPortConfig(
                port_id=f"{peer_protocol.value}-peer-store",
                protocol=peer_protocol,
                role=GpuPortRole.PEER_LINK,
                direction=GpuPortDirection.EGRESS,
                capabilities=(
                    GpuPortCapability.PEER_STORE_EGRESS,
                    GpuPortCapability.CEILING_OVERRIDE,
                ),
                declared_ceiling=peer_store_ceiling,
            )
        )
    return GpuDeviceConfig(
        device_id=device_id
        or f"{architecture.profile_id}-{peer_protocol.value}-device",
        ports=tuple(ports),
        collective_producer=collective_producer,
    )


__all__ = [
    "GPU_DEVICE_CONFIG_VERSION",
    "GPU_DEVICE_IMPLEMENTATION",
    "GPU_PORT_CONFIG_VERSION",
    "MECHANISM_CAPABILITIES",
    "TRANSPORT_CONTROL_CAPABILITIES",
    "UALINK_1_0_DATA_GTPS",
    "UALINK_1_0_SIGNALING_GTPS",
    "GpuCollectiveProducer",
    "GpuDevice",
    "GpuDeviceConfig",
    "GpuPort",
    "GpuPortApplicability",
    "GpuPortCapability",
    "GpuPortCeiling",
    "GpuPortCeilingProvenance",
    "GpuPortConfig",
    "GpuPortDirection",
    "GpuPortProtocol",
    "GpuPortReport",
    "GpuPortRole",
    "GpuVendorPortReport",
    "declared_ualink_ceiling",
    "declared_xgmi_ceiling",
    "default_gpu_device_config",
    "vendor_peer_gpu_device_config",
]
