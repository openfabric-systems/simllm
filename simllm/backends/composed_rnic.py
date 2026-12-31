"""Project composed native RNIC observations into the core runtime seam.

The external composed producer owns every mutable WQE lifecycle. This module
validates its immutable Tier A observation rows and adapts one selected row to
``NativeRnicSession``. Transaction state below tracks projection consumption
only. It never advances a WQE, network port, queue, or simulator clock.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from simllm.backends.rnic_records import (
    DeclaredRxServiceConfig,
    rnic_session_config_from_json,
)
from simllm.core.packet_port import (
    PacketPortContext,
    PacketPortError,
    PacketPortLedger,
    validate_packet_observation,
)
from simllm.core.runtime import (
    SemanticWqeSubmission,
    WqeLifecycleProjection,
)

NATIVE_AUTHORITY = "SimllmNativeRnicSession"
COMPOSED_CELL_FAMILIES = ("scalar", "dma", "rx_serialized")
DMA_OBSERVATION_ARMS = ("host_bounce", "gpu_direct", "gpu_p2p_direct", "host_dma")
DMA_PAYLOAD_COMPLETER_KINDS = ("host", "gpu")
RX_SERVICE_MODES = ("serialized_packet_beats", "fluid")
RX_READY_SEMANTICS = ("continuously_ready",)
TIER_A_EXPECTATION_SCHEMA = "simllm-rnic-tier-a-expectations-v1"
TIER_A_OBSERVATION_SCHEMA = "simllm-rnic-tier-a-observations-v1"
TIER_A_OBSERVATION_SCHEMA_V2 = "simllm-rnic-tier-a-observations-v2"
TIER_A_DMA_OBSERVATION_SCHEMA = "simllm-rnic-dma-observations-v1"
TIER_A_RX_SERVICE_OBSERVATION_SCHEMA = "simllm-rnic-rx-service-observations-v1"


class ComposedRnicObservationError(ValueError):
    """A composed producer row cannot be projected without disagreement."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ComposedRnicObservationError(message)


def _object(value: Any, name: str) -> dict[str, Any]:
    _require(isinstance(value, dict), f"{name} must be an object")
    return value


def _array(value: Any, name: str) -> list[Any]:
    _require(isinstance(value, list), f"{name} must be an array")
    return value


def _integer(value: Any, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool),
        f"{name} must be an integer",
    )
    return value


def _exact_keys(value: dict[str, Any], expected: set[str], name: str) -> None:
    actual = set(value)
    _require(
        actual == expected,
        f"{name} keys differ: missing={sorted(expected - actual)}, "
        f"unexpected={sorted(actual - expected)}",
    )


@dataclass(frozen=True)
class ComposedWqeObservation:
    """One validated native WQE and htsim terminal projection."""

    ordinal: int
    native_wqe_id: int
    eligible_at_ps: int
    network_started_at_ps: int
    network_finished_at_ps: int
    completed_at_ps: int
    network_accepted_at_ps: int | None = None
    first_packet_at_ps: int | None = None
    last_packet_at_ps: int | None = None
    packet_tx_started_at_ps: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _require(self.ordinal >= 0, "composed WQE ordinal must be nonnegative")
        _require(self.native_wqe_id > 0, "composed WQE ID must be positive")
        _require(
            0
            <= self.eligible_at_ps
            <= self.network_started_at_ps
            <= self.network_finished_at_ps
            <= self.completed_at_ps,
            "composed WQE timestamps are not monotonic",
        )
        packet_fields = (
            self.network_accepted_at_ps,
            self.first_packet_at_ps,
            self.last_packet_at_ps,
        )
        if any(value is not None for value in packet_fields) or bool(
            self.packet_tx_started_at_ps
        ):
            _require(
                all(value is not None for value in packet_fields)
                and bool(self.packet_tx_started_at_ps),
                "composed ABI-v2 packet evidence is only partially present",
            )
            _require(
                isinstance(self.packet_tx_started_at_ps, tuple)
                and all(
                    isinstance(value, int) and not isinstance(value, bool)
                    for value in self.packet_tx_started_at_ps
                ),
                "composed packet TX starts must be an integer tuple",
            )
            accepted = self.network_accepted_at_ps
            first = self.first_packet_at_ps
            last = self.last_packet_at_ps
            assert accepted is not None
            assert first is not None
            assert last is not None
            _require(
                tuple(sorted(self.packet_tx_started_at_ps))
                == self.packet_tx_started_at_ps,
                "composed packet TX starts are not monotonic",
            )
            _require(
                first == min(self.packet_tx_started_at_ps)
                and last == max(self.packet_tx_started_at_ps),
                "composed packet timeline did not derive from TX-start events",
            )
            _require(
                self.eligible_at_ps
                <= accepted
                <= first
                <= last
                <= self.network_finished_at_ps
                and self.network_started_at_ps == first,
                "composed ABI-v2 packet timestamps are not monotonic",
            )


@dataclass(frozen=True)
class ComposedDmaEvidence:
    """Validated PCIe fabric and endpoint evidence attached to one DMA cell."""

    arm: str
    lane_count: int
    host_endpoint_id: int
    nic_endpoint_id: int
    gpu_endpoint_id: int
    payload_completer_endpoint_id: int
    payload_completer_kind: str
    staging_transfers: int
    staging_completed_ps: int
    staging_link_bytes: int
    pcie_transactions: int
    gpu_completer_useful_bytes: int
    gpu_requester_useful_bytes: int
    nic_requester_useful_bytes: int
    host_completer_useful_bytes: int
    attributed_requester_transactions: int
    attributed_completer_transactions: int

    def __post_init__(self) -> None:
        _require(
            self.arm in DMA_OBSERVATION_ARMS,
            f"composed DMA arm {self.arm!r} is unsupported",
        )
        _require(self.lane_count > 0, "composed DMA lane_count must be positive")
        _require(
            self.payload_completer_kind in DMA_PAYLOAD_COMPLETER_KINDS,
            f"composed DMA payload completer kind {self.payload_completer_kind!r} is invalid",
        )
        _require(
            self.pcie_transactions > 0,
            "composed DMA cell must record positive PCIe transactions",
        )
        _require(
            self.staging_transfers >= 0
            and self.staging_completed_ps >= 0
            and self.staging_link_bytes >= 0,
            "composed DMA staging counters must be nonnegative",
        )
        _require(
            (self.staging_transfers == 0)
            == (self.staging_completed_ps == 0)
            == (self.staging_link_bytes == 0),
            "composed DMA staging fields disagree on whether staging occurred",
        )
        _require(
            self.gpu_completer_useful_bytes >= 0
            and self.gpu_requester_useful_bytes >= 0
            and self.nic_requester_useful_bytes >= 0
            and self.host_completer_useful_bytes >= 0
            and self.attributed_requester_transactions >= 0
            and self.attributed_completer_transactions >= 0,
            "composed DMA endpoint byte or transaction counts must be nonnegative",
        )
        _require(
            self.attributed_requester_transactions
            == self.attributed_completer_transactions,
            "composed DMA endpoint attribution does not conserve transactions",
        )
        if self.host_endpoint_id != 0 or self.nic_endpoint_id != 0:
            _require(
                self.host_endpoint_id > 0
                and self.nic_endpoint_id > 0
                and self.host_endpoint_id != self.nic_endpoint_id,
                "composed DMA host and NIC endpoints must be distinct and positive",
            )
        if self.arm == "gpu_direct":
            _require(
                self.gpu_endpoint_id > 0
                and self.payload_completer_endpoint_id == self.gpu_endpoint_id
                and self.payload_completer_kind == "gpu"
                and self.staging_transfers == 0,
                "composed DMA gpu_direct evidence disagrees with GPU completer ownership",
            )
        elif self.arm == "host_bounce":
            _require(
                self.gpu_endpoint_id > 0
                and self.payload_completer_endpoint_id == self.host_endpoint_id
                and self.payload_completer_kind == "host"
                and self.staging_transfers > 0,
                "composed DMA host_bounce evidence disagrees with staged host completion",
            )
        elif self.arm == "gpu_p2p_direct":
            _require(
                self.gpu_endpoint_id > 0
                and self.payload_completer_endpoint_id == self.gpu_endpoint_id
                and self.payload_completer_kind == "gpu"
                and self.staging_transfers > 0,
                "composed DMA gpu_p2p_direct evidence disagrees with peer-staged GPU completion",
            )


@dataclass(frozen=True)
class ComposedRxWqeTimeline:
    """Per-WQE responder receive-service milestones distinct from transport and CQE."""

    ordinal: int
    wqe_id: int
    first_rx_at_ps: int
    last_rx_at_ps: int
    first_service_debit_ps: int
    last_service_debit_ps: int
    rx_service_drain_span_ps: int
    service_beat_events: int

    def __post_init__(self) -> None:
        _require(self.ordinal >= 0, "composed RX WQE ordinal must be nonnegative")
        _require(self.wqe_id > 0, "composed RX WQE ID must be positive")
        _require(
            0 <= self.first_rx_at_ps <= self.last_rx_at_ps,
            "composed RX arrival timestamps are not monotonic",
        )
        _require(
            self.first_rx_at_ps
            <= self.first_service_debit_ps
            <= self.last_service_debit_ps,
            "composed RX service debit timestamps are not monotonic",
        )
        _require(
            self.rx_service_drain_span_ps
            == self.last_service_debit_ps - self.first_rx_at_ps,
            "composed RX drain span disagrees with last_service_debit_ps - first_rx_at_ps",
        )
        _require(
            self.service_beat_events >= 0,
            "composed RX service beat events must be nonnegative",
        )


@dataclass(frozen=True)
class ComposedRxServiceEvidence:
    """Validated declared receive-service config and responder drain evidence."""

    cell_id: str
    mode: str
    effective_hardware_sha256: str
    session_config: dict[str, Any]
    declared_service: DeclaredRxServiceConfig | None
    mtu_bytes: int
    one_way_wire_ps: int
    cqe_write_service_ps: int
    total_service_beat_events: int
    responder_packets_admitted: int
    responder_wire_bytes_admitted: int
    responder_high_watermark_bytes: int
    responder_final_occupancy_bytes: int
    responder_has_pending_service: bool
    wqe_timelines: tuple[ComposedRxWqeTimeline, ...]

    def __post_init__(self) -> None:
        _require(
            isinstance(self.cell_id, str) and bool(self.cell_id.strip()),
            "composed RX cell_id must be nonblank",
        )
        _require(
            self.mode in RX_SERVICE_MODES,
            f"composed RX mode {self.mode!r} is unsupported",
        )
        _require(self.mtu_bytes > 0, "composed RX mtu_bytes must be positive")
        _require(
            self.one_way_wire_ps >= 0 and self.cqe_write_service_ps >= 0,
            "composed RX wire and CQE write latencies must be nonnegative",
        )
        _require(
            self.responder_final_occupancy_bytes == 0
            and self.responder_has_pending_service is False,
            "composed RX responder did not drain and quiesce cleanly",
        )
        _require(
            self.responder_packets_admitted > 0
            and self.responder_wire_bytes_admitted > 0,
            "composed RX responder recorded no admitted packets",
        )
        try:
            parsed_cfg = rnic_session_config_from_json(self.session_config)
        except (TypeError, ValueError) as exc:
            raise ComposedRnicObservationError(
                f"composed RX session_config failed validation: {exc}"
            ) from exc
        _require(
            parsed_cfg.hardware_config_sha256 == self.effective_hardware_sha256,
            "composed RX effective_hardware_sha256 disagrees with session_config",
        )
        assert parsed_cfg.effective_hardware is not None
        network_cfg = parsed_cfg.effective_hardware["network"]
        if self.mode == "serialized_packet_beats":
            _require(
                isinstance(self.declared_service, DeclaredRxServiceConfig),
                "serialized RX evidence requires DeclaredRxServiceConfig",
            )
            assert self.declared_service is not None
            _require(
                "receive_service" in network_cfg
                and dict(network_cfg["receive_service"])
                == self.declared_service.to_effective_hardware_dict(),
                "composed RX declared_service disagrees with effective_hardware.network",
            )
            _require(
                self.total_service_beat_events > 0
                and self.responder_high_watermark_bytes > 0,
                "serialized RX cell must record positive beat events and occupancy",
            )
            _require(
                all(row.service_beat_events > 0 for row in self.wqe_timelines)
                and sum(row.service_beat_events for row in self.wqe_timelines)
                == self.total_service_beat_events,
                "serialized RX per-WQE beat counts do not sum to total beat events",
            )
        else:
            _require(
                self.declared_service is None
                and "receive_service" not in network_cfg,
                "fluid RX control must omit receive_service",
            )
            _require(
                self.total_service_beat_events == 0
                and all(row.service_beat_events == 0 for row in self.wqe_timelines),
                "fluid RX control cannot record serialized beat events",
            )


@dataclass(frozen=True)
class ComposedRnicCell:
    """One exact structural fixture cell emitted by the composed producer."""

    payload_bytes: int
    link_rate_gbps: int
    doorbell_service_ps: int
    wqes: tuple[ComposedWqeObservation, ...]
    jct_ps: int
    network_abi_version: int = 1
    cell_family: str = "scalar"
    dma_evidence: ComposedDmaEvidence | None = None
    rx_service_evidence: ComposedRxServiceEvidence | None = None

    def __post_init__(self) -> None:
        _require(self.payload_bytes > 0, "composed payload must be positive")
        _require(self.link_rate_gbps > 0, "composed link rate must be positive")
        _require(
            self.doorbell_service_ps >= 0,
            "composed doorbell service must be nonnegative",
        )
        _require(len(self.wqes) in {1, 2}, "composed cell must contain one or two WQEs")
        _require(
            self.network_abi_version in {1, 2},
            "composed cell uses an unsupported NetworkPort ABI",
        )
        _require(
            self.cell_family in COMPOSED_CELL_FAMILIES,
            f"composed cell uses an unsupported cell family {self.cell_family!r}",
        )
        _require(
            tuple(wqe.ordinal for wqe in self.wqes) == tuple(range(len(self.wqes))),
            "composed WQE ordinals must be contiguous",
        )
        if self.cell_family == "scalar":
            _require(
                self.dma_evidence is None and self.rx_service_evidence is None,
                "scalar composed cell cannot carry DMA or RX-service evidence",
            )
            _require(
                all(
                    wqe.eligible_at_ps == self.doorbell_service_ps
                    for wqe in self.wqes
                ),
                "composed WQE eligibility disagrees with doorbell service",
            )
        elif self.cell_family == "rx_serialized":
            _require(
                self.dma_evidence is None,
                "rx_serialized composed cell cannot carry DMA evidence",
            )
            _require(
                self.network_abi_version == 2,
                "rx_serialized composed cell requires NetworkPort ABI v2",
            )
            _require(
                all(
                    wqe.eligible_at_ps == self.doorbell_service_ps
                    for wqe in self.wqes
                ),
                "rx_serialized WQE eligibility disagrees with doorbell service",
            )
            if self.rx_service_evidence is not None:
                _require(
                    isinstance(self.rx_service_evidence, ComposedRxServiceEvidence),
                    "rx_service_evidence must be a ComposedRxServiceEvidence instance",
                )
                _require(
                    len(self.rx_service_evidence.wqe_timelines) == len(self.wqes),
                    "rx_service_evidence WQE timeline count disagrees with WQEs",
                )
                for obs_wqe, rx_wqe in zip(
                    self.wqes, self.rx_service_evidence.wqe_timelines
                ):
                    _require(
                        rx_wqe.ordinal == obs_wqe.ordinal
                        and rx_wqe.wqe_id == obs_wqe.native_wqe_id,
                        "rx_service_evidence WQE identity disagrees with WQE row",
                    )
                    if self.rx_service_evidence.mode == "serialized_packet_beats":
                        _require(
                            rx_wqe.first_rx_at_ps > 0
                            and rx_wqe.first_service_debit_ps > rx_wqe.first_rx_at_ps
                            and 0
                            < rx_wqe.rx_service_drain_span_ps
                            < rx_wqe.last_service_debit_ps
                            < obs_wqe.network_finished_at_ps
                            < obs_wqe.completed_at_ps,
                            "serialized RX cell conflates component drain with "
                            "transport delivery or request completion",
                        )
        else:
            _require(
                self.rx_service_evidence is None,
                "DMA composed cell cannot carry RX-service evidence",
            )
            _require(
                self.doorbell_service_ps == 0,
                "composed DMA cell must carry zero scalar doorbell service",
            )
            eligibilities = tuple(wqe.eligible_at_ps for wqe in self.wqes)
            _require(
                all(value > 0 for value in eligibilities),
                "composed DMA WQE eligibility must be strictly positive from PCIe admission",
            )
            _require(
                eligibilities == tuple(sorted(eligibilities)),
                "composed DMA WQE eligibilities must be monotonic",
            )
            if self.dma_evidence is not None:
                _require(
                    isinstance(self.dma_evidence, ComposedDmaEvidence),
                    "composed DMA evidence must be a ComposedDmaEvidence instance",
                )
                _require(
                    self.wqes[0].eligible_at_ps
                    > self.dma_evidence.staging_completed_ps,
                    "composed DMA WQE admission must follow staging and PCIe descriptor reads",
                )
                _require(
                    all(
                        wqe.completed_at_ps > wqe.network_finished_at_ps
                        for wqe in self.wqes
                    ),
                    "composed DMA CQE visibility must follow positive PCIe CQE write",
                )
        _require(
            self.jct_ps == max(wqe.completed_at_ps for wqe in self.wqes),
            "composed JCT disagrees with WQE completion",
        )
        packet_enabled = tuple(
            wqe.first_packet_at_ps is not None for wqe in self.wqes
        )
        _require(
            all(packet_enabled) if self.network_abi_version == 2 else not any(packet_enabled),
            "composed packet evidence disagrees with the selected ABI",
        )

    @property
    def wqe_count(self) -> int:
        return len(self.wqes)


def _packet_tx_starts(ledger: PacketPortLedger, wqe_id: int, name: str) -> tuple[int, ...]:
    starts = tuple(
        row.event_time_ps for row in ledger.events
        if row.wqe_id == wqe_id and row.event_kind == "packet_tx_started"
        and row.packet_kind in {"data", "retransmission"}
    )
    _require(bool(starts), f"{name} has no explicit data TX-start event")
    return tuple(starts)


def _parse_wqe(
    value: Any,
    name: str,
    *,
    network_abi_version: int,
    port_ledger: PacketPortLedger | None,
) -> ComposedWqeObservation:
    row = _object(value, name)
    packet_keys = (
        {
            "first_packet_at_ps",
            "last_packet_at_ps",
            "first_rx_at_ps",
            "last_rx_at_ps",
        }
        if network_abi_version == 2
        else set()
    )
    _exact_keys(
        row,
        {
            "ordinal",
            "wqe_id",
            "eligible_at_ps",
            "network_accepted_at_ps",
            "port_tx_at_ps",
            "terminal_kind",
            "terminal_at_ps",
            "cqe_status",
            "cqe_visible_at_ps",
            "polled_at_ps",
        }
        | packet_keys,
        name,
    )
    ordinal = _integer(row["ordinal"], f"{name}.ordinal")
    native_wqe_id = _integer(row["wqe_id"], f"{name}.wqe_id")
    eligible = _integer(row["eligible_at_ps"], f"{name}.eligible_at_ps")
    accepted = _integer(
        row["network_accepted_at_ps"],
        f"{name}.network_accepted_at_ps",
    )
    port_tx = _integer(row["port_tx_at_ps"], f"{name}.port_tx_at_ps")
    terminal = _integer(row["terminal_at_ps"], f"{name}.terminal_at_ps")
    cqe_visible = _integer(
        row["cqe_visible_at_ps"],
        f"{name}.cqe_visible_at_ps",
    )
    completed = _integer(row["polled_at_ps"], f"{name}.polled_at_ps")
    _require(native_wqe_id > 0, f"{name} has a zero native WQE ID")
    _require(
        row["terminal_kind"] == "delivered" and row["cqe_status"] == "success",
        f"{name} is not a successful native completion",
    )
    _require(
        0 <= eligible <= accepted <= port_tx <= terminal <= cqe_visible <= completed,
        f"{name} timestamps are not monotonic",
    )
    first_packet = None
    last_packet = None
    packet_tx_starts: tuple[int, ...] = ()
    started = port_tx
    if network_abi_version == 2:
        first_packet = _integer(
            row["first_packet_at_ps"], f"{name}.first_packet_at_ps"
        )
        last_packet = _integer(
            row["last_packet_at_ps"], f"{name}.last_packet_at_ps"
        )
        assert port_ledger is not None
        packet_tx_starts = _packet_tx_starts(port_ledger, native_wqe_id, name)
        admissions = tuple(x for x in port_ledger.admissions if x.producer_id == native_wqe_id)
        terminals = tuple(x for x in port_ledger.terminals if x.producer_id == native_wqe_id)
        _require(len(admissions) == len(terminals) == 1,
                 f"{name} has no unique admitted and retired port extent")
        admission, port_terminal = admissions[0], terminals[0]
        _require(admission.eligible_at_ps == accepted,
                 f"{name} network acceptance disagrees with port admission")
        _require(port_terminal.extent_token == admission.extent_token
                 and port_terminal.kind == row["terminal_kind"]
                 and port_terminal.at_ps == terminal,
                 f"{name} completion disagrees with port terminal")
        rx_arrivals = tuple(
            x.event_time_ps for x in port_ledger.events
            if x.wqe_id == native_wqe_id and x.event_kind == "packet_rx_arrived"
        )
        first_rx = _integer(row["first_rx_at_ps"], f"{name}.first_rx_at_ps")
        last_rx = _integer(row["last_rx_at_ps"], f"{name}.last_rx_at_ps")
        _require(bool(rx_arrivals) and first_rx == min(rx_arrivals)
                 and last_rx == max(rx_arrivals),
                 f"{name} receiver boundaries disagree with packet arrivals")
        _require(port_tx == first_packet, f"{name} port TX disagrees with first packet issue")
        started = first_packet
    else:
        _require(
            accepted == started,
            f"{name} does not use the frozen zero-admission fixture",
        )
    return ComposedWqeObservation(
        ordinal=ordinal,
        native_wqe_id=native_wqe_id,
        eligible_at_ps=eligible,
        network_started_at_ps=started,
        network_finished_at_ps=terminal,
        completed_at_ps=completed,
        network_accepted_at_ps=accepted if network_abi_version == 2 else None,
        first_packet_at_ps=first_packet,
        last_packet_at_ps=last_packet,
        packet_tx_started_at_ps=packet_tx_starts,
    )


def _parse_dma_evidence(
    value: Any,
    name: str,
    *,
    payload_bytes: int,
    wqe_count: int,
) -> ComposedDmaEvidence:
    row = _object(value, name)
    _exact_keys(
        row,
        {
            "arm",
            "lane_count",
            "host_endpoint_id",
            "nic_endpoint_id",
            "gpu_endpoint_id",
            "payload_completer_endpoint_id",
            "payload_completer_kind",
            "staging_transfers",
            "staging_completed_ps",
            "staging_link_bytes",
            "pcie_transactions",
            "gpu_completer_useful_bytes",
            "gpu_requester_useful_bytes",
            "nic_requester_useful_bytes",
            "host_completer_useful_bytes",
            "attributed_requester_transactions",
            "attributed_completer_transactions",
        },
        name,
    )
    arm = row["arm"]
    completer_kind = row["payload_completer_kind"]
    _require(isinstance(arm, str), f"{name}.arm must be a string")
    _require(
        isinstance(completer_kind, str),
        f"{name}.payload_completer_kind must be a string",
    )
    evidence = ComposedDmaEvidence(
        arm=arm,
        lane_count=_integer(row["lane_count"], f"{name}.lane_count"),
        host_endpoint_id=_integer(
            row["host_endpoint_id"], f"{name}.host_endpoint_id"
        ),
        nic_endpoint_id=_integer(
            row["nic_endpoint_id"], f"{name}.nic_endpoint_id"
        ),
        gpu_endpoint_id=_integer(
            row["gpu_endpoint_id"], f"{name}.gpu_endpoint_id"
        ),
        payload_completer_endpoint_id=_integer(
            row["payload_completer_endpoint_id"],
            f"{name}.payload_completer_endpoint_id",
        ),
        payload_completer_kind=completer_kind,
        staging_transfers=_integer(
            row["staging_transfers"], f"{name}.staging_transfers"
        ),
        staging_completed_ps=_integer(
            row["staging_completed_ps"], f"{name}.staging_completed_ps"
        ),
        staging_link_bytes=_integer(
            row["staging_link_bytes"], f"{name}.staging_link_bytes"
        ),
        pcie_transactions=_integer(
            row["pcie_transactions"], f"{name}.pcie_transactions"
        ),
        gpu_completer_useful_bytes=_integer(
            row["gpu_completer_useful_bytes"],
            f"{name}.gpu_completer_useful_bytes",
        ),
        gpu_requester_useful_bytes=_integer(
            row["gpu_requester_useful_bytes"],
            f"{name}.gpu_requester_useful_bytes",
        ),
        nic_requester_useful_bytes=_integer(
            row["nic_requester_useful_bytes"],
            f"{name}.nic_requester_useful_bytes",
        ),
        host_completer_useful_bytes=_integer(
            row["host_completer_useful_bytes"],
            f"{name}.host_completer_useful_bytes",
        ),
        attributed_requester_transactions=_integer(
            row["attributed_requester_transactions"],
            f"{name}.attributed_requester_transactions",
        ),
        attributed_completer_transactions=_integer(
            row["attributed_completer_transactions"],
            f"{name}.attributed_completer_transactions",
        ),
    )
    total_payload = payload_bytes * wqe_count
    if evidence.arm == "gpu_direct":
        _require(
            evidence.gpu_completer_useful_bytes == total_payload
            and evidence.gpu_requester_useful_bytes == 0,
            f"{name} gpu_direct useful byte attribution disagrees with payload",
        )
    elif evidence.arm == "host_bounce":
        _require(
            evidence.gpu_completer_useful_bytes == 0
            and evidence.gpu_requester_useful_bytes == total_payload
            and evidence.staging_transfers == wqe_count,
            f"{name} host_bounce useful byte attribution disagrees with payload",
        )
    elif evidence.arm == "gpu_p2p_direct":
        _require(
            evidence.gpu_completer_useful_bytes == 2 * total_payload
            and evidence.gpu_requester_useful_bytes == total_payload
            and evidence.staging_transfers == wqe_count,
            f"{name} gpu_p2p_direct useful byte attribution disagrees with peer-staged payload",
        )
    return evidence


def _parse_cell(
    value: Any,
    name: str,
    expected_wqes: int,
    network_abi_version: int,
    *,
    cell_family: str = "scalar",
) -> ComposedRnicCell:
    cell = _object(value, name)
    expected_keys = {
        "payload_bytes",
        "link_rate_gbps",
        "doorbell_service_ps",
        "authority",
        "device",
        "port",
        "wqes",
        "cqe_order",
        "jct_ps",
    }
    if cell_family == "dma":
        expected_keys |= {"cell_family", "dma_evidence"}
    elif cell_family == "rx_serialized":
        expected_keys |= {"cell_family", "rx_service_evidence"}
    _exact_keys(
        cell,
        expected_keys,
        name,
    )
    if cell_family == "dma":
        _require(
            cell["cell_family"] == "dma",
            f"{name}.cell_family must be 'dma'",
        )
    elif cell_family == "rx_serialized":
        _require(
            cell["cell_family"] == "rx_serialized",
            f"{name}.cell_family must be 'rx_serialized'",
        )
    payload = _integer(cell["payload_bytes"], f"{name}.payload_bytes")
    rate = _integer(cell["link_rate_gbps"], f"{name}.link_rate_gbps")
    doorbell = _integer(
        cell["doorbell_service_ps"],
        f"{name}.doorbell_service_ps",
    )
    jct = _integer(cell["jct_ps"], f"{name}.jct_ps")
    _require(payload > 0 and rate > 0, f"{name} has a nonpositive fixture input")
    _require(doorbell >= 0, f"{name} has a negative doorbell service")

    authority = _object(cell["authority"], f"{name}.authority")
    _require(
        authority
        == {
            "mode": "structural",
            "native_session_constructed": 1,
            "native_posts": expected_wqes,
            "legacy_ledger_constructed": 0,
            "legacy_posts": 0,
            "legacy_mutations": 0,
        },
        f"{name} violates sole native authority",
    )
    device = _object(cell["device"], f"{name}.device")
    counters = _object(device.get("counters"), f"{name}.device.counters")
    _require(
        counters
        == {
            "posted_wqes": expected_wqes,
            "network_accepted": expected_wqes,
            "network_delivered": expected_wqes,
            "network_dropped": 0,
        },
        f"{name} native counters do not conserve WQEs",
    )
    _require(
        device.get("has_pending_physical_work") is False
        and device.get("occupied_sq_entries") == 0
        and device.get("completion_queue_depth") == 0
        and device.get("unpublished_wqes") == 0
        and device.get("fatal") is False,
        f"{name} did not quiesce cleanly",
    )
    port = _object(cell["port"], f"{name}.port")
    expected_port_keys = {"issued", "terminals", "live_tokens"}
    if network_abi_version == 2:
        expected_port_keys.add("packet_events")
    _exact_keys(port, expected_port_keys, f"{name}.port")
    issued = _array(port.get("issued"), f"{name}.port.issued")
    terminals = _array(port.get("terminals"), f"{name}.port.terminals")
    live_tokens = _array(port.get("live_tokens"), f"{name}.port.live_tokens")
    _require(
        len(issued) == expected_wqes
        and len(terminals) == expected_wqes
        and not live_tokens,
        f"{name} port token ledger is not quiescent",
    )
    port_ledger = None
    if network_abi_version == 2:
        try:
            port_ledger = validate_packet_observation(
                port, PacketPortContext(session_id=name, port_id="native-wire-port"),
            )
        except (PacketPortError, KeyError, TypeError) as exc:
            raise ComposedRnicObservationError(f"{name} invalid packet lifecycle: {exc}") from exc
        _require(all(row["payload_bytes"] == payload for row in issued),
                 f"{name} admitted extent bytes disagree with the cell payload")

    raw_wqes = _array(cell["wqes"], f"{name}.wqes")
    _require(len(raw_wqes) == expected_wqes, f"{name} has the wrong WQE count")
    wqes = tuple(
        _parse_wqe(
            row,
            f"{name}.wqes[{index}]",
            network_abi_version=network_abi_version,
            port_ledger=port_ledger,
        )
        for index, row in enumerate(raw_wqes)
    )
    _require(
        tuple(wqe.ordinal for wqe in wqes) == tuple(range(expected_wqes)),
        f"{name} WQE ordinals are not contiguous",
    )
    native_ids = tuple(wqe.native_wqe_id for wqe in wqes)
    _require(len(set(native_ids)) == len(native_ids), f"{name} repeats a WQE ID")
    if network_abi_version == 2:
        for raw_wqe, wqe in zip(raw_wqes, wqes):
            admissions = [row for row in issued if row["wqe_id"] == wqe.native_wqe_id]
            _require(len(admissions) == 1 and admissions[0]["port_tx_at_ps"] == raw_wqe["port_tx_at_ps"],
                     f"{name} issued port TX disagrees with WQE projection")
    _require(
        tuple(_array(cell["cqe_order"], f"{name}.cqe_order")) == native_ids,
        f"{name} CQE order disagrees with native WQE order",
    )
    dma_evidence = None
    rx_service_evidence = None
    if cell_family == "scalar":
        _require(
            all(wqe.eligible_at_ps == doorbell for wqe in wqes),
            f"{name} doorbell completion disagrees with D",
        )
    elif cell_family == "rx_serialized":
        _require(
            all(wqe.eligible_at_ps == doorbell for wqe in wqes),
            f"{name} doorbell completion disagrees with D",
        )
        rx_service_evidence = _parse_rx_service_evidence(
            cell["rx_service_evidence"],
            f"{name}.rx_service_evidence",
            raw_wqes=raw_wqes,
            wqes=wqes,
        )
    else:
        _require(
            doorbell == 0,
            f"{name} DMA cell cannot advertise nonzero scalar doorbell service",
        )
        dma_evidence = _parse_dma_evidence(
            cell["dma_evidence"],
            f"{name}.dma_evidence",
            payload_bytes=payload,
            wqe_count=expected_wqes,
        )
    _require(
        jct == max(wqe.completed_at_ps for wqe in wqes),
        f"{name} JCT disagrees with native CQ polling",
    )
    return ComposedRnicCell(
        payload,
        rate,
        doorbell,
        wqes,
        jct,
        network_abi_version,
        cell_family=cell_family,
        dma_evidence=dma_evidence,
        rx_service_evidence=rx_service_evidence,
    )


@dataclass(frozen=True)
class ComposedRnicObservations:
    """Validated lookup over the composed htsim Tier A structural matrix."""

    single_wqe: dict[tuple[int, int, int], ComposedRnicCell]
    fifo: dict[tuple[int, int], ComposedRnicCell]
    network_abi_version: int = 1

    @classmethod
    def from_json(cls, value: Any) -> ComposedRnicObservations:
        root = _object(value, "composed observations")
        schema = root.get("schema")
        if schema == TIER_A_OBSERVATION_SCHEMA:
            network_abi_version = 1
            _require(
                "network_abi_version" not in root,
                "ABI-v1 composed observations advertise a version field",
            )
        elif schema == TIER_A_OBSERVATION_SCHEMA_V2:
            network_abi_version = _integer(
                root.get("network_abi_version"),
                "network_abi_version",
            )
            _require(
                network_abi_version == 2,
                "ABI-v2 composed observations advertise the wrong version",
            )
        else:
            raise ComposedRnicObservationError(
                "composed observations use the wrong schema"
            )
        _require(root.get("factory") == "htsim", "composed factory is not htsim")
        single_rows = _array(root.get("single_wqe"), "single_wqe")
        fifo_rows = _array(root.get("fifo"), "fifo")
        single: dict[tuple[int, int, int], ComposedRnicCell] = {}
        for index, raw in enumerate(single_rows):
            cell = _parse_cell(
                raw,
                f"single_wqe[{index}]",
                1,
                network_abi_version,
            )
            key = (
                cell.payload_bytes,
                cell.link_rate_gbps,
                cell.doorbell_service_ps,
            )
            _require(key not in single, f"single_wqe repeats cell {key}")
            single[key] = cell
        fifo: dict[tuple[int, int], ComposedRnicCell] = {}
        for index, raw in enumerate(fifo_rows):
            cell = _parse_cell(
                raw,
                f"fifo[{index}]",
                2,
                network_abi_version,
            )
            _require(cell.payload_bytes == 4096, "FIFO payload is not 4 KiB")
            key = (cell.link_rate_gbps, cell.doorbell_service_ps)
            _require(key not in fifo, f"fifo repeats cell {key}")
            fifo[key] = cell

        expected_single = {
            (payload, rate, doorbell)
            for payload in (4096, 1_048_576)
            for rate in (200, 400)
            for doorbell in (0, 1000)
        }
        expected_fifo = {
            (rate, doorbell) for rate in (200, 400) for doorbell in (0, 1000)
        }
        _require(set(single) == expected_single, "single-WQE matrix is incomplete")
        _require(set(fifo) == expected_fifo, "FIFO matrix is incomplete")
        return cls(
            single_wqe=single,
            fifo=fifo,
            network_abi_version=network_abi_version,
        )

    @classmethod
    def read(cls, path: str | Path) -> ComposedRnicObservations:
        source = Path(path)
        try:
            value = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ComposedRnicObservationError(
                f"cannot read composed observations {source}: {error}"
            ) from error
        return cls.from_json(value)


@dataclass(frozen=True)
class ComposedRnicDmaObservations:
    """Validated lookup over native DMA-mode composed RNIC observations."""

    single_wqe: dict[tuple[str, int, int, int], ComposedRnicCell]
    fifo: dict[tuple[str, int, int, int], ComposedRnicCell]
    network_abi_version: int = 1

    @classmethod
    def from_json(cls, value: Any) -> ComposedRnicDmaObservations:
        root = _object(value, "composed DMA observations")
        _exact_keys(
            root,
            {"schema", "factory", "network_abi_version", "single_wqe", "fifo"},
            "composed DMA observations",
        )
        if root.get("schema") != TIER_A_DMA_OBSERVATION_SCHEMA:
            raise ComposedRnicObservationError(
                "composed DMA observations use the wrong schema"
            )
        _require(root.get("factory") == "htsim", "composed factory is not htsim")
        network_abi_version = _integer(
            root.get("network_abi_version"),
            "network_abi_version",
        )
        _require(
            network_abi_version in {1, 2},
            "composed DMA observations advertise an unsupported NetworkPort ABI",
        )
        single_rows = _array(root.get("single_wqe"), "single_wqe")
        fifo_rows = _array(root.get("fifo"), "fifo")
        _require(
            bool(single_rows) or bool(fifo_rows),
            "composed DMA observations must contain at least one cell",
        )
        single: dict[tuple[str, int, int, int], ComposedRnicCell] = {}
        for index, raw in enumerate(single_rows):
            cell = _parse_cell(
                raw,
                f"single_wqe[{index}]",
                1,
                network_abi_version,
                cell_family="dma",
            )
            assert cell.dma_evidence is not None
            key = (
                cell.dma_evidence.arm,
                cell.payload_bytes,
                cell.dma_evidence.lane_count,
                cell.link_rate_gbps,
            )
            _require(key not in single, f"single_wqe repeats DMA cell {key}")
            single[key] = cell
        fifo: dict[tuple[str, int, int, int], ComposedRnicCell] = {}
        for index, raw in enumerate(fifo_rows):
            cell = _parse_cell(
                raw,
                f"fifo[{index}]",
                2,
                network_abi_version,
                cell_family="dma",
            )
            assert cell.dma_evidence is not None
            key = (
                cell.dma_evidence.arm,
                cell.payload_bytes,
                cell.dma_evidence.lane_count,
                cell.link_rate_gbps,
            )
            _require(key not in fifo, f"fifo repeats DMA cell {key}")
            fifo[key] = cell
        return cls(
            single_wqe=single,
            fifo=fifo,
            network_abi_version=network_abi_version,
        )

    @classmethod
    def read(cls, path: str | Path) -> ComposedRnicDmaObservations:
        source = Path(path)
        try:
            value = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ComposedRnicObservationError(
                f"cannot read composed DMA observations {source}: {error}"
            ) from error
        return cls.from_json(value)


def _parse_rx_service_evidence(
    value: Any,
    name: str,
    *,
    raw_wqes: list[Any],
    wqes: tuple[ComposedWqeObservation, ...],
) -> ComposedRxServiceEvidence:
    row = _object(value, name)
    _exact_keys(
        row,
        {
            "cell_id",
            "mode",
            "effective_hardware_sha256",
            "session_config",
            "declared_service",
            "mtu_bytes",
            "one_way_wire_ps",
            "cqe_write_service_ps",
            "total_service_beat_events",
            "responder_packets_admitted",
            "responder_wire_bytes_admitted",
            "responder_high_watermark_bytes",
            "responder_final_occupancy_bytes",
            "responder_has_pending_service",
            "wqe_timelines",
        },
        name,
    )
    cell_id = row["cell_id"]
    mode = row["mode"]
    sha = row["effective_hardware_sha256"]
    _require(isinstance(cell_id, str), f"{name}.cell_id must be a string")
    _require(isinstance(mode, str), f"{name}.mode must be a string")
    _require(isinstance(sha, str), f"{name}.effective_hardware_sha256 must be a string")
    session_cfg = _object(row["session_config"], f"{name}.session_config")
    raw_declared = row["declared_service"]
    declared_service: DeclaredRxServiceConfig | None = None
    if raw_declared is not None:
        try:
            declared_service = DeclaredRxServiceConfig.from_effective_hardware_dict(
                raw_declared, f"{name}.declared_service"
            )
        except (TypeError, ValueError) as exc:
            raise ComposedRnicObservationError(
                f"{name}.declared_service failed validation: {exc}"
            ) from exc
    has_pending = row["responder_has_pending_service"]
    _require(
        isinstance(has_pending, bool),
        f"{name}.responder_has_pending_service must be boolean",
    )
    raw_timelines = _array(row["wqe_timelines"], f"{name}.wqe_timelines")
    _require(
        len(raw_timelines) == len(wqes),
        f"{name}.wqe_timelines count disagrees with cell WQEs",
    )
    timelines: list[ComposedRxWqeTimeline] = []
    for index, (raw_tl, raw_wqe) in enumerate(zip(raw_timelines, raw_wqes)):
        tl_name = f"{name}.wqe_timelines[{index}]"
        tl = _object(raw_tl, tl_name)
        _exact_keys(
            tl,
            {
                "ordinal",
                "wqe_id",
                "first_rx_at_ps",
                "last_rx_at_ps",
                "first_service_debit_ps",
                "last_service_debit_ps",
                "rx_service_drain_span_ps",
                "service_beat_events",
            },
            tl_name,
        )
        first_rx = _integer(tl["first_rx_at_ps"], f"{tl_name}.first_rx_at_ps")
        last_rx = _integer(tl["last_rx_at_ps"], f"{tl_name}.last_rx_at_ps")
        _require(
            first_rx == raw_wqe["first_rx_at_ps"]
            and last_rx == raw_wqe["last_rx_at_ps"],
            f"{tl_name} RX boundaries disagree with WQE observation row",
        )
        timelines.append(
            ComposedRxWqeTimeline(
                ordinal=_integer(tl["ordinal"], f"{tl_name}.ordinal"),
                wqe_id=_integer(tl["wqe_id"], f"{tl_name}.wqe_id"),
                first_rx_at_ps=first_rx,
                last_rx_at_ps=last_rx,
                first_service_debit_ps=_integer(
                    tl["first_service_debit_ps"],
                    f"{tl_name}.first_service_debit_ps",
                ),
                last_service_debit_ps=_integer(
                    tl["last_service_debit_ps"],
                    f"{tl_name}.last_service_debit_ps",
                ),
                rx_service_drain_span_ps=_integer(
                    tl["rx_service_drain_span_ps"],
                    f"{tl_name}.rx_service_drain_span_ps",
                ),
                service_beat_events=_integer(
                    tl["service_beat_events"],
                    f"{tl_name}.service_beat_events",
                ),
            )
        )
    return ComposedRxServiceEvidence(
        cell_id=cell_id,
        mode=mode,
        effective_hardware_sha256=sha,
        session_config=session_cfg,
        declared_service=declared_service,
        mtu_bytes=_integer(row["mtu_bytes"], f"{name}.mtu_bytes"),
        one_way_wire_ps=_integer(row["one_way_wire_ps"], f"{name}.one_way_wire_ps"),
        cqe_write_service_ps=_integer(
            row["cqe_write_service_ps"], f"{name}.cqe_write_service_ps"
        ),
        total_service_beat_events=_integer(
            row["total_service_beat_events"],
            f"{name}.total_service_beat_events",
        ),
        responder_packets_admitted=_integer(
            row["responder_packets_admitted"],
            f"{name}.responder_packets_admitted",
        ),
        responder_wire_bytes_admitted=_integer(
            row["responder_wire_bytes_admitted"],
            f"{name}.responder_wire_bytes_admitted",
        ),
        responder_high_watermark_bytes=_integer(
            row["responder_high_watermark_bytes"],
            f"{name}.responder_high_watermark_bytes",
        ),
        responder_final_occupancy_bytes=_integer(
            row["responder_final_occupancy_bytes"],
            f"{name}.responder_final_occupancy_bytes",
        ),
        responder_has_pending_service=has_pending,
        wqe_timelines=tuple(timelines),
    )


@dataclass(frozen=True)
class ComposedRnicRxServiceObservations:
    """Validated lookup over coupled native declared-receive-service cells."""

    cells: dict[str, ComposedRnicCell]
    hash_records: dict[str, dict[str, Any]]
    network_abi_version: int = 2

    @classmethod
    def from_json(cls, value: Any) -> ComposedRnicRxServiceObservations:
        root = _object(value, "composed RX service observations")
        _exact_keys(
            root,
            {"schema", "factory", "network_abi_version", "cells", "hash_records"},
            "composed RX service observations",
        )
        if root.get("schema") != TIER_A_RX_SERVICE_OBSERVATION_SCHEMA:
            raise ComposedRnicObservationError(
                "composed RX service observations use the wrong schema"
            )
        _require(root.get("factory") == "htsim", "composed factory is not htsim")
        abi_version = _integer(
            root.get("network_abi_version"), "network_abi_version"
        )
        _require(
            abi_version == 2,
            "composed RX service observations require NetworkPort ABI v2",
        )
        raw_cells = _array(root.get("cells"), "cells")
        _require(bool(raw_cells), "composed RX service observations have no cells")
        cells: dict[str, ComposedRnicCell] = {}
        for index, raw in enumerate(raw_cells):
            row_obj = _object(raw, f"cells[{index}]")
            raw_wqes = _array(row_obj.get("wqes"), f"cells[{index}].wqes")
            _require(
                len(raw_wqes) in {1, 2},
                f"cells[{index}] must contain 1 or 2 WQEs",
            )
            cell = _parse_cell(
                row_obj,
                f"cells[{index}]",
                len(raw_wqes),
                abi_version,
                cell_family="rx_serialized",
            )
            assert cell.rx_service_evidence is not None
            cid = cell.rx_service_evidence.cell_id
            _require(cid not in cells, f"cells repeats cell_id {cid!r}")
            cells[cid] = cell
        raw_hashes = _object(root.get("hash_records"), "hash_records")
        hash_records: dict[str, dict[str, Any]] = {}
        for key, raw_rec in raw_hashes.items():
            rec_obj = _object(raw_rec, f"hash_records.{key}")
            try:
                parsed = rnic_session_config_from_json(rec_obj)
            except (TypeError, ValueError) as exc:
                raise ComposedRnicObservationError(
                    f"hash_records.{key} failed session config validation: {exc}"
                ) from exc
            assert parsed.hardware_config_sha256 is not None
            hash_records[key] = rec_obj
        return cls(
            cells=cells,
            hash_records=hash_records,
            network_abi_version=abi_version,
        )

    @classmethod
    def read(cls, path: str | Path) -> ComposedRnicRxServiceObservations:
        source = Path(path)
        try:
            value = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ComposedRnicObservationError(
                f"cannot read composed RX service observations {source}: {error}"
            ) from error
        return cls.from_json(value)


def invoke_composed_tier_a_producer(
    producer: str | Path,
    expectations: str | Path,
    observations: str | Path,
    *,
    network_abi_version: int = 1,
) -> list[str]:
    """Invoke the frozen Tier A port-factory producer and return its argv."""

    producer_path = Path(producer).resolve(strict=True)
    expectations_path = Path(expectations).resolve(strict=True)
    observations_path = Path(observations).resolve(strict=False)
    _require(
        not observations_path.exists(),
        f"composed observation file already exists: {observations_path}",
    )
    _require(
        network_abi_version in {1, 2},
        "composed producer uses an unsupported NetworkPort ABI",
    )
    command = [
        str(producer_path),
        "--factory",
        "htsim",
    ]
    if network_abi_version == 2:
        command.extend(["--network-abi-version", "2"])
    command.extend(
        [
            "--expectations",
            str(expectations_path),
            "--observations",
            str(observations_path),
        ]
    )
    subprocess.run(command, check=True)
    _require(
        observations_path.is_file(),
        "composed producer returned without publishing observations",
    )
    return command


class ComposedRnicSession:
    """Read-only native timing adapter satisfying ``NativeRnicSession``."""

    authority_name = NATIVE_AUTHORITY

    def __init__(self, cell: ComposedRnicCell, *, session_id: str) -> None:
        if not isinstance(cell, ComposedRnicCell):
            raise TypeError("cell must be a ComposedRnicCell")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a nonblank string")
        self.cell = cell
        self.session_id = session_id
        self._committed_transactions = 0
        self._committed_wqes = 0
        self._active: _ComposedRnicTransaction | None = None

    @property
    def committed_transactions(self) -> int:
        return self._committed_transactions

    @property
    def committed_wqes(self) -> int:
        return self._committed_wqes

    def begin_transaction(self) -> _ComposedRnicTransaction:
        if self._active is not None:
            raise RuntimeError("composed RNIC session already has an active transaction")
        transaction = _ComposedRnicTransaction(
            self,
            transaction_index=self._committed_transactions,
            sequence_base=self._committed_wqes,
        )
        self._active = transaction
        return transaction

    def _commit(self, transaction: _ComposedRnicTransaction) -> None:
        if self._active is not transaction:
            raise RuntimeError("composed RNIC transaction is not active")
        self._committed_transactions += 1
        self._committed_wqes += self.cell.wqe_count
        self._active = None

    def _abort(self, transaction: _ComposedRnicTransaction) -> None:
        if self._active is transaction:
            self._active = None


class _ComposedRnicTransaction:
    """Atomic consumption of one immutable native observation cell."""

    authority_name = NATIVE_AUTHORITY

    def __init__(
        self,
        session: ComposedRnicSession,
        *,
        transaction_index: int,
        sequence_base: int,
    ) -> None:
        self._session = session
        self._transaction_index = transaction_index
        self._sequence_base = sequence_base
        self._projections: list[WqeLifecycleProjection] = []
        self._prepared = False
        self._finished = False

    @property
    def random_draw_count(self) -> int:
        return 0

    def submit(self, submission: SemanticWqeSubmission) -> WqeLifecycleProjection:
        if self._finished or self._prepared:
            raise RuntimeError("composed RNIC transaction no longer accepts submissions")
        if not isinstance(submission, SemanticWqeSubmission):
            raise TypeError("submission must be a SemanticWqeSubmission")
        ordinal = len(self._projections)
        if ordinal >= self._session.cell.wqe_count:
            raise ValueError("graph submitted more WQEs than the selected native cell")
        if submission.payload_bytes != self._session.cell.payload_bytes:
            raise ValueError("semantic payload disagrees with the selected native cell")

        observed = self._session.cell.wqes[ordinal]
        offset = submission.eligible_at_ps
        doorbell_started = offset
        doorbell_completed = offset + observed.eligible_at_ps
        network_eligible = doorbell_completed
        network_started = offset + observed.network_started_at_ps
        network_finished = offset + observed.network_finished_at_ps
        completed = offset + observed.completed_at_ps
        escaped_execution = submission.execution_id.replace(":", "%3A")
        escaped_operation = submission.operation_id.replace(":", "%3A")
        endpoint = f"{self._session.session_id}:rank-{submission.source_rank}"
        sequence = self._sequence_base + ordinal + 1
        projection = WqeLifecycleProjection(
            authority=self.authority_name,
            execution_id=submission.execution_id,
            operation_id=submission.operation_id,
            wqe_id=(
                f"native-wqe:{escaped_execution}:{escaped_operation}:"
                f"{submission.extent_index}"
            ),
            native_wqe_id=(
                f"{self._session.session_id}:transaction-{self._transaction_index}:"
                f"wqe-{observed.native_wqe_id}"
            ),
            sq_id=f"{endpoint}:sq",
            rq_id=(
                f"{self._session.session_id}:rank-{submission.destination_rank}:rq"
            ),
            cq_id=f"{endpoint}:cq",
            qp_id=f"{endpoint}:qp",
            rnic_id=f"{endpoint}:rnic",
            source_rank=submission.source_rank,
            destination_rank=submission.destination_rank,
            payload_bytes=submission.payload_bytes,
            goal_tag=submission.goal_tag,
            extent_index=submission.extent_index,
            sq_post_sequence=sequence,
            cq_post_sequence=sequence,
            submitted_at_ps=submission.submitted_at_ps,
            eligible_at_ps=submission.eligible_at_ps,
            started_at_ps=network_started,
            finished_at_ps=network_finished,
            completed_at_ps=completed,
            channel_id=submission.channel_id,
            nccl_command_id=submission.nccl_command_id,
            doorbell_started_at_ps=doorbell_started,
            doorbell_completed_at_ps=doorbell_completed,
            network_eligible_at_ps=network_eligible,
            network_started_at_ps=network_started,
            network_finished_at_ps=network_finished,
            network_accepted_at_ps=(
                offset + observed.network_accepted_at_ps
                if observed.network_accepted_at_ps is not None
                else None
            ),
            first_packet_at_ps=(
                offset + observed.first_packet_at_ps
                if observed.first_packet_at_ps is not None
                else None
            ),
            last_packet_at_ps=(
                offset + observed.last_packet_at_ps
                if observed.last_packet_at_ps is not None
                else None
            ),
            packet_tx_started_at_ps=tuple(
                offset + value for value in observed.packet_tx_started_at_ps
            ),
        )
        self._projections.append(projection)
        return projection

    def prepare(self) -> None:
        if self._finished:
            raise RuntimeError("composed RNIC transaction is already finished")
        if len(self._projections) != self._session.cell.wqe_count:
            raise ValueError("graph did not consume every WQE in the selected native cell")
        self._prepared = True

    def commit(self) -> None:
        if self._finished:
            raise RuntimeError("composed RNIC transaction is already finished")
        if not self._prepared:
            raise RuntimeError("composed RNIC transaction must prepare before commit")
        self._session._commit(self)
        self._finished = True

    def abort(self) -> None:
        if self._finished:
            return
        self._session._abort(self)
        self._finished = True


__all__ = [
    "COMPOSED_CELL_FAMILIES",
    "NATIVE_AUTHORITY",
    "TIER_A_DMA_OBSERVATION_SCHEMA",
    "TIER_A_RX_SERVICE_OBSERVATION_SCHEMA",
    "ComposedDmaEvidence",
    "ComposedRnicCell",
    "ComposedRnicDmaObservations",
    "ComposedRnicObservationError",
    "ComposedRnicObservations",
    "ComposedRnicRxServiceObservations",
    "ComposedRnicSession",
    "ComposedRxServiceEvidence",
    "ComposedRxWqeTimeline",
    "ComposedWqeObservation",
    "DeclaredRxServiceConfig",
    "invoke_composed_tier_a_producer",
]
