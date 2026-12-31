#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fake_network.h"
#include "simllm/rnic/rnic_device.h"
#include "simllm/rnic/session_record.h"

namespace {

using simllm::rnic::CompletionEntry;
using simllm::rnic::CompletionStatus;
using simllm::rnic::NetworkEvent;
using simllm::rnic::NetworkEventKind;
using simllm::rnic::NetworkEventScope;
using simllm::rnic::NetworkPacketKind;
using simllm::rnic::NetworkPort;
using simllm::rnic::NetworkPortCapabilities;
using simllm::rnic::NetworkSubmitResult;
using simllm::rnic::NetworkToken;
using simllm::rnic::NetworkTxDescriptor;
using simllm::rnic::Picoseconds;
using simllm::rnic::RnicAuthorityAudit;
using simllm::rnic::RnicAuthoritySelection;
using simllm::rnic::RnicDevice;
using simllm::rnic::RnicDeviceAttachments;
using simllm::rnic::RnicDeviceConfig;
using simllm::rnic::RnicHardwareMode;
using simllm::rnic::RnicRxOutcome;
using simllm::rnic::RnicRxPacket;
using simllm::rnic::RnicRxPipeline;
using simllm::rnic::RnicRxReadySemantics;
using simllm::rnic::RnicRxResult;
using simllm::rnic::RnicRxServiceMode;
using simllm::rnic::RnicSessionConfigRecord;
using simllm::rnic::RnicTransportService;
using simllm::rnic::WorkRequest;
using simllm::rnic::WqeId;
using simllm::rnic::WqeOpcode;
using simllm::rnic::WqeRecord;
using simllm::rnic::kNetworkPortAbiVersionV1;
using simllm::rnic::kNetworkPortAbiVersionV2;
using simllm::rnic::makeStructuralSessionConfigRecord;
using simllm::rnic::renderRnicSessionConfigJson;

constexpr std::uint64_t kPicosecondsPerSecond = UINT64_C(1000000000000);
constexpr std::uint32_t kRequesterQpn = 31;
constexpr std::uint32_t kResponderQpn = 31;
constexpr std::uint32_t kRequesterSource = 7;
constexpr std::uint32_t kResponderSource = 8;

template <typename T>
T required(const std::optional<T>& value, const char* field) {
    if (!value.has_value()) {
        throw std::logic_error(std::string("missing native field: ") + field);
    }
    return *value;
}

const char* completionStatusName(CompletionStatus status) {
    switch (status) {
    case CompletionStatus::Success:
        return "success";
    case CompletionStatus::TransportError:
        return "transport_error";
    case CompletionStatus::NetworkRejected:
        return "network_rejected";
    }
    throw std::logic_error("unknown completion status");
}

const char* packetKindName(NetworkPacketKind kind) {
    switch (kind) {
    case NetworkPacketKind::Data:
        return "data";
    case NetworkPacketKind::Retransmission:
        return "retransmission";
    case NetworkPacketKind::Ack:
        return "ack";
    case NetworkPacketKind::Nak:
        return "nak";
    case NetworkPacketKind::Cnp:
        return "cnp";
    case NetworkPacketKind::Pfc:
        return "pfc";
    case NetworkPacketKind::OtherControl:
        return "other_control";
    }
    throw std::logic_error("unknown packet kind");
}

const char* packetEventKindName(NetworkEventKind kind) {
    switch (kind) {
    case NetworkEventKind::PacketTxStarted:
        return "packet_tx_started";
    case NetworkEventKind::PacketTxFinished:
        return "packet_tx_finished";
    case NetworkEventKind::PacketRxArrived:
        return "packet_rx_arrived";
    case NetworkEventKind::Delivered:
        return "delivered";
    case NetworkEventKind::Dropped:
        return "dropped";
    default:
        break;
    }
    throw std::logic_error("unsupported packet event kind");
}

std::optional<Picoseconds> earlierTime(
    std::optional<Picoseconds> lhs,
    std::optional<Picoseconds> rhs) {
    if (!lhs.has_value()) {
        return rhs;
    }
    if (!rhs.has_value()) {
        return lhs;
    }
    return std::min(*lhs, *rhs);
}

struct RecordedPacketEvent {
    NetworkToken attempt_token{0};
    WqeId wqe_id{0};
    NetworkEventKind kind{NetworkEventKind::PacketTxStarted};
    Picoseconds event_time_ps{0};
    std::uint32_t packet_index{0};
    std::uint32_t transmission_attempt{0};
    std::uint64_t payload_offset_bytes{0};
    std::uint64_t payload_bytes{0};
    std::uint64_t wire_bytes{0};
    NetworkPacketKind packet_kind{NetworkPacketKind::Data};
};

enum class WireStage : std::uint8_t {
    TxFinished = 0,
    RxArrived = 1,
    DeliveredToRequester = 2,
};

struct PendingWireEvent {
    Picoseconds at_ps{0};
    WireStage stage{WireStage::TxFinished};
    NetworkToken token{0};
    WqeId wqe_id{0};
    std::uint32_t packet_index{0};
    std::uint32_t transmission_attempt{0};
    std::uint64_t payload_offset_bytes{0};
    std::uint64_t payload_bytes{0};
    std::uint64_t wire_bytes{0};
    bool last_of_wqe{false};
};

class CoupledRxWirePort final : public NetworkPort {
public:
    CoupledRxWirePort(
        std::uint64_t link_rate_gbps,
        Picoseconds one_way_latency_ps,
        std::uint64_t expected_wqe_payload_bytes,
        std::uint64_t wire_header_bytes = 64)
        : link_bps_(link_rate_gbps * UINT64_C(1000000000)),
          one_way_latency_ps_(one_way_latency_ps),
          expected_wqe_payload_bytes_(expected_wqe_payload_bytes),
          wire_header_bytes_(wire_header_bytes) {
        if (link_bps_ == 0 || expected_wqe_payload_bytes_ == 0) {
            throw std::invalid_argument(
                "coupled RX wire port requires positive rate and payload");
        }
    }

    NetworkPortCapabilities capabilities() const noexcept override {
        NetworkPortCapabilities caps;
        caps.abi_version = kNetworkPortAbiVersionV2;
        caps.packet_attempt_events = true;
        return caps;
    }

    NetworkSubmitResult trySubmit(
        const NetworkTxDescriptor& descriptor,
        Picoseconds now_ps) override {
        if (descriptor.abi_version != kNetworkPortAbiVersionV2) {
            return NetworkSubmitResult::rejected();
        }
        const NetworkToken token = next_token_++;
        std::uint64_t& cursor = payload_cursor_[descriptor.wqe_id];
        const std::uint64_t payload_offset = cursor;
        if (descriptor.transmission_attempt == 0) {
            cursor += descriptor.payload_bytes;
        }
        const bool last_of_wqe =
            (payload_offset + descriptor.payload_bytes)
            == expected_wqe_payload_bytes_;
        const std::uint64_t wire_bytes =
            descriptor.payload_bytes + wire_header_bytes_;
        const Picoseconds start = std::max(now_ps, link_free_at_ps_);
        const Picoseconds finish = start + serialize(wire_bytes * 8U);
        link_free_at_ps_ = finish;
        const Picoseconds arrival = finish + one_way_latency_ps_;

        const NetworkPacketKind pkt_kind =
            descriptor.transmission_attempt == 0
            ? NetworkPacketKind::Data
            : NetworkPacketKind::Retransmission;
        attempts_.emplace(
            token,
            AttemptMeta{
                descriptor.wqe_id,
                descriptor.extent_index,
                descriptor.transmission_attempt,
                payload_offset,
                descriptor.payload_bytes,
                wire_bytes,
                pkt_kind,
                last_of_wqe,
            });
        events_.push_back(RecordedPacketEvent{
            UINT64_C(1000000) + token,
            descriptor.wqe_id,
            NetworkEventKind::PacketTxStarted,
            now_ps,
            descriptor.extent_index,
            descriptor.transmission_attempt,
            payload_offset,
            descriptor.payload_bytes,
            wire_bytes,
            pkt_kind,
        });

        enqueue(PendingWireEvent{
            finish,
            WireStage::TxFinished,
            token,
            descriptor.wqe_id,
            descriptor.extent_index,
            descriptor.transmission_attempt,
            payload_offset,
            descriptor.payload_bytes,
            wire_bytes,
            last_of_wqe,
        });
        enqueue(PendingWireEvent{
            arrival,
            WireStage::RxArrived,
            token,
            descriptor.wqe_id,
            descriptor.extent_index,
            descriptor.transmission_attempt,
            payload_offset,
            descriptor.payload_bytes,
            wire_bytes,
            last_of_wqe,
        });
        ++inflight_;
        return NetworkSubmitResult::accepted(token);
    }

    void scheduleDeliveryToRequester(NetworkToken token, Picoseconds drained_at_ps) {
        const AttemptMeta& meta = attempts_.at(token);
        const Picoseconds delivered_at = drained_at_ps + one_way_latency_ps_;
        enqueue(PendingWireEvent{
            delivered_at,
            WireStage::DeliveredToRequester,
            token,
            meta.wqe_id,
            meta.packet_index,
            meta.transmission_attempt,
            meta.payload_offset_bytes,
            meta.payload_bytes,
            meta.wire_bytes,
            meta.last_of_wqe,
        });
    }

    void recordObservedEvent(NetworkToken token, NetworkEventKind kind, Picoseconds at_ps) {
        const AttemptMeta& meta = attempts_.at(token);
        events_.push_back(RecordedPacketEvent{
            UINT64_C(1000000) + token,
            meta.wqe_id,
            kind,
            at_ps,
            meta.packet_index,
            meta.transmission_attempt,
            meta.payload_offset_bytes,
            meta.payload_bytes,
            meta.wire_bytes,
            meta.packet_kind,
        });
        if (kind == NetworkEventKind::Delivered
            || kind == NetworkEventKind::Dropped) {
            if (inflight_ == 0) {
                throw std::logic_error("coupled wire port inflight underflow");
            }
            --inflight_;
        }
    }

    bool hasDue(Picoseconds now_ps) const noexcept {
        return !pending_.empty() && pending_.begin()->first.first <= now_ps;
    }

    PendingWireEvent popNextDue(Picoseconds now_ps) {
        if (!hasDue(now_ps)) {
            throw std::logic_error("no due coupled wire event");
        }
        const PendingWireEvent ev = pending_.begin()->second;
        pending_.erase(pending_.begin());
        return ev;
    }

    std::optional<Picoseconds> nextEventTime() const noexcept {
        if (pending_.empty()) {
            return std::nullopt;
        }
        return pending_.begin()->first.first;
    }

    bool hasInflight() const noexcept {
        return inflight_ != 0 || !pending_.empty();
    }

    const std::vector<RecordedPacketEvent>& events() const noexcept {
        return events_;
    }

private:
    struct AttemptMeta {
        WqeId wqe_id{0};
        std::uint32_t packet_index{0};
        std::uint32_t transmission_attempt{0};
        std::uint64_t payload_offset_bytes{0};
        std::uint64_t payload_bytes{0};
        std::uint64_t wire_bytes{0};
        NetworkPacketKind packet_kind{NetworkPacketKind::Data};
        bool last_of_wqe{false};
    };

    using QueueKey = std::pair<Picoseconds, std::uint64_t>;

    Picoseconds serialize(std::uint64_t bits) {
        const std::uint64_t scaled = bits * kPicosecondsPerSecond;
        const std::uint64_t numerator = scaled + serialize_remainder_;
        serialize_remainder_ = numerator % link_bps_;
        return static_cast<Picoseconds>(numerator / link_bps_);
    }

    void enqueue(const PendingWireEvent& ev) {
        const std::uint64_t stage_rank = static_cast<std::uint64_t>(ev.stage);
        const std::uint64_t order = (stage_rank << 48U) | (next_seq_++);
        pending_.emplace(QueueKey{ev.at_ps, order}, ev);
    }

    std::uint64_t link_bps_{0};
    Picoseconds one_way_latency_ps_{0};
    std::uint64_t expected_wqe_payload_bytes_{0};
    std::uint64_t wire_header_bytes_{64};
    std::uint64_t serialize_remainder_{0};
    Picoseconds link_free_at_ps_{0};
    NetworkToken next_token_{1};
    std::uint64_t next_seq_{1};
    std::size_t inflight_{0};
    std::map<WqeId, std::uint64_t> payload_cursor_;
    std::map<NetworkToken, AttemptMeta> attempts_;
    std::map<QueueKey, PendingWireEvent> pending_;
    std::vector<RecordedPacketEvent> events_;
};

struct RxCellSpec {
    std::string cell_id;
    std::uint64_t payload_bytes{21};
    std::uint64_t mtu_bytes{4096};
    std::size_t wqe_count{1};
    std::uint64_t link_rate_gbps{200};
    Picoseconds doorbell_service_ps{1000};
    Picoseconds one_way_wire_ps{1800};
    Picoseconds cqe_write_service_ps{1000};
    bool rx_enabled{true};
    RnicRxServiceMode service_mode{RnicRxServiceMode::SerializedPacketBeats};
    std::uint64_t beat_bytes{64};
    Picoseconds period_ps{5000};
    Picoseconds phase_ps{2500};
    std::uint64_t token_capacity_bytes{4224};
    std::uint64_t drain_bps{UINT64_C(160000000000)};
    std::uint64_t ingress_bytes{262016};
};

RnicDeviceConfig buildEndpointConfig(
    const RxCellSpec& spec,
    std::uint32_t qpn,
    std::uint32_t source) {
    RnicDeviceConfig cfg;
    cfg.identity.qpn = qpn;
    cfg.identity.policy_context_token = 4100;
    cfg.work_queue.sq_id = 301;
    cfg.work_queue.cq_id = 303;
    cfg.work_queue.source = source;
    cfg.work_queue.qpn = qpn;
    cfg.work_queue.policy_context_token = 4100;
    cfg.work_queue.sq_depth = 16;
    cfg.work_queue.cq_depth = 16;
    cfg.work_queue.doorbell_service_ps = spec.doorbell_service_ps;
    cfg.work_queue.wqe_fetch_service_ps = 0;
    cfg.work_queue.qpc_lookup_service_ps = 0;
    cfg.work_queue.scheduler_service_ps = 0;
    cfg.work_queue.cqe_write_service_ps = spec.cqe_write_service_ps;
    cfg.qpc.enabled = false;
    cfg.dma.enabled = false;
    cfg.network.enabled = true;
    cfg.network.abi_version = kNetworkPortAbiVersionV2;
    cfg.network.packetization.enabled = true;
    cfg.network.packetization.mtu_bytes = spec.mtu_bytes;
    cfg.network.packetization.wire_header_bytes = 64;
    cfg.network.packetization.wire_bps_per_qp =
        spec.link_rate_gbps * UINT64_C(1000000000);
    cfg.network.receive.enabled = spec.rx_enabled;
    if (spec.rx_enabled) {
        cfg.network.receive.ingress_bytes = spec.ingress_bytes;
        cfg.network.receive.drain_bps = spec.drain_bps;
        cfg.network.receive.service.mode = spec.service_mode;
        cfg.network.receive.service.ready =
            RnicRxReadySemantics::ContinuouslyReady;
        if (spec.service_mode == RnicRxServiceMode::SerializedPacketBeats) {
            cfg.network.receive.service.beat_bytes = spec.beat_bytes;
            cfg.network.receive.service.period_ps = spec.period_ps;
            cfg.network.receive.service.phase_ps = spec.phase_ps;
            cfg.network.receive.service.token_capacity_bytes =
                spec.token_capacity_bytes;
        }
    }
    return cfg;
}

NetworkEvent makeDownstreamAttemptEvent(
    NetworkEventKind kind,
    NetworkToken token,
    WqeId wqe_id,
    Picoseconds at_ps) {
    NetworkEvent ev;
    ev.abi_version = kNetworkPortAbiVersionV2;
    ev.scope = NetworkEventScope::PacketAttempt;
    ev.kind = kind;
    ev.token = token;
    ev.wqe_id = wqe_id;
    ev.event_time_ps = at_ps;
    return ev;
}

struct WqeRxServiceStats {
    std::optional<Picoseconds> first_rx_at_ps;
    std::optional<Picoseconds> last_rx_at_ps;
    std::optional<Picoseconds> first_service_debit_ps;
    std::optional<Picoseconds> last_service_debit_ps;
    std::uint64_t service_beat_events{0};
};

struct PendingResponderDrain {
    NetworkToken downstream_token{0};
    WqeId wqe_id{0};
    std::uint64_t cumulative_wire_end{0};
};

std::string renderCellJson(const RxCellSpec& spec) {
    CoupledRxWirePort requester_port(
        spec.link_rate_gbps,
        spec.one_way_wire_ps,
        spec.payload_bytes);
    simllm::rnic::testing::FakeV2NetworkConfig inert_peer_cfg;
    inert_peer_cfg.link_bps = spec.link_rate_gbps * UINT64_C(1000000000);
    simllm::rnic::testing::FakeV2NetworkPort responder_tx_port(inert_peer_cfg);

    RnicDeviceAttachments req_att;
    req_att.network_port = &requester_port;
    RnicDevice requester(
        buildEndpointConfig(spec, kRequesterQpn, kRequesterSource), req_att);

    RnicDeviceAttachments resp_att;
    resp_att.network_port = &responder_tx_port;
    RnicDevice responder(
        buildEndpointConfig(spec, kResponderQpn, kResponderSource), resp_att);

    const RnicSessionConfigRecord req_cfg_rec =
        makeStructuralSessionConfigRecord(
            spec.cell_id, "rnic-rx-service-projection", requester);
    const RnicSessionConfigRecord resp_cfg_rec =
        makeStructuralSessionConfigRecord(
            spec.cell_id, "rnic-rx-service-projection", responder);
    if (req_cfg_rec.hardware_config_sha256
        != resp_cfg_rec.hardware_config_sha256) {
        throw std::logic_error(
            "symmetric requester and responder hardware hashes diverged");
    }

    RnicAuthorityAudit authority(
        RnicHardwareMode::Structural, RnicAuthoritySelection{true, false});

    for (std::size_t ordinal = 0; ordinal < spec.wqe_count; ++ordinal) {
        WorkRequest wr;
        wr.wr_id = UINT64_C(500) + static_cast<std::uint64_t>(ordinal);
        wr.flow_id = UINT64_C(900) + static_cast<std::uint64_t>(ordinal);
        wr.flow_tag = 1000U + static_cast<std::uint32_t>(ordinal);
        wr.destination = kResponderSource;
        wr.payload_bytes = spec.payload_bytes;
        wr.opcode = WqeOpcode::Send;
        wr.signaled = true;
        requester.postSend(wr, 0);
    }
    authority.noteNativePost(static_cast<std::uint64_t>(spec.wqe_count));
    requester.ringDoorbell(0);

    std::map<WqeId, WqeRxServiceStats> wqe_stats;
    std::deque<PendingResponderDrain> pending_drains;
    std::vector<CompletionEntry> completions;
    Picoseconds jct_ps = 0;
    std::uint64_t total_beat_events = 0;
    std::uint64_t cumulative_admitted_wire = 0;
    std::uint64_t unattributed_packets = 0;
    std::uint64_t unattributed_wire_bytes = 0;
    std::uint32_t next_rx_psn = 0;

    auto current_responder_service_bytes =
        [&responder, &spec]() -> std::uint64_t {
        const RnicRxPipeline* rx = responder.rxPipeline();
        if (rx == nullptr
            || spec.service_mode != RnicRxServiceMode::SerializedPacketBeats) {
            return 0;
        }
        return rx->counters().wire_bytes_admitted - rx->ingressOccupancyBytes();
    };

    Picoseconds now_ps = 0;
    std::size_t outer_guard = 0;
    for (;;) {
        if (++outer_guard > 200000) {
            throw std::logic_error(
                "coupled RX cell exceeded iteration budget");
        }
        std::size_t inner_guard = 0;
        for (;;) {
            if (++inner_guard > 10000) {
                throw std::logic_error(
                    "coupled RX cell zero-time pump did not converge");
            }
            bool moved = false;

            const std::uint64_t prev_serviced =
                current_responder_service_bytes();
            responder.progress(now_ps);
            const std::uint64_t curr_serviced =
                current_responder_service_bytes();
            if (curr_serviced > prev_serviced) {
                moved = true;
                if (pending_drains.empty()) {
                    throw std::logic_error(
                        "responder debited service bytes without pending packet");
                }
                const PendingResponderDrain& front = pending_drains.front();
                WqeRxServiceStats& stats = wqe_stats[front.wqe_id];
                ++total_beat_events;
                ++stats.service_beat_events;
                if (!stats.first_service_debit_ps.has_value()) {
                    stats.first_service_debit_ps = now_ps;
                }
                if (curr_serviced == front.cumulative_wire_end) {
                    stats.last_service_debit_ps = now_ps;
                    requester_port.scheduleDeliveryToRequester(
                        front.downstream_token, now_ps);
                    pending_drains.pop_front();
                } else if (curr_serviced > front.cumulative_wire_end) {
                    throw std::logic_error(
                        "responder crossed packet boundary in a single beat");
                }
            }

            if (requester_port.hasDue(now_ps)) {
                moved = true;
                const PendingWireEvent ev = requester_port.popNextDue(now_ps);
                if (ev.stage == WireStage::TxFinished) {
                    requester_port.recordObservedEvent(
                        ev.token, NetworkEventKind::PacketTxFinished, now_ps);
                    requester.onNetworkEvent(makeDownstreamAttemptEvent(
                        NetworkEventKind::PacketTxFinished,
                        ev.token,
                        ev.wqe_id,
                        now_ps));
                } else if (ev.stage == WireStage::RxArrived) {
                    requester_port.recordObservedEvent(
                        ev.token, NetworkEventKind::PacketRxArrived, now_ps);
                    requester.onNetworkEvent(makeDownstreamAttemptEvent(
                        NetworkEventKind::PacketRxArrived,
                        ev.token,
                        ev.wqe_id,
                        now_ps));
                    WqeRxServiceStats& stats = wqe_stats[ev.wqe_id];
                    if (!stats.first_rx_at_ps.has_value()
                        || now_ps < *stats.first_rx_at_ps) {
                        stats.first_rx_at_ps = now_ps;
                    }
                    if (!stats.last_rx_at_ps.has_value()
                        || now_ps > *stats.last_rx_at_ps) {
                        stats.last_rx_at_ps = now_ps;
                    }
                    if (responder.rxPipeline() != nullptr) {
                        RnicRxPacket rx_pkt;
                        rx_pkt.qpn = kResponderQpn;
                        rx_pkt.source = kRequesterSource;
                        rx_pkt.psn = next_rx_psn++;
                        rx_pkt.payload_bytes = ev.payload_bytes;
                        rx_pkt.wire_bytes = ev.wire_bytes;
                        rx_pkt.service =
                            RnicTransportService::ReliableConnected;
                        rx_pkt.kind = NetworkPacketKind::Data;
                        rx_pkt.last_of_message = ev.last_of_wqe;
                        const RnicRxResult verdict =
                            responder.onReceivedPacket(rx_pkt, now_ps);
                        if (verdict.outcome != RnicRxOutcome::Delivered) {
                            throw std::logic_error(
                                "unexpected responder packet discard");
                        }
                        if (spec.service_mode
                            == RnicRxServiceMode::SerializedPacketBeats) {
                            cumulative_admitted_wire += ev.wire_bytes;
                            pending_drains.push_back(PendingResponderDrain{
                                ev.token,
                                ev.wqe_id,
                                cumulative_admitted_wire,
                            });
                        } else {
                            if (!stats.first_service_debit_ps.has_value()) {
                                stats.first_service_debit_ps = now_ps;
                            }
                            stats.last_service_debit_ps = now_ps;
                            requester_port.scheduleDeliveryToRequester(
                                ev.token, now_ps);
                        }
                    } else {
                        ++unattributed_packets;
                        unattributed_wire_bytes += ev.wire_bytes;
                        if (!stats.first_service_debit_ps.has_value()) {
                            stats.first_service_debit_ps = now_ps;
                        }
                        stats.last_service_debit_ps = now_ps;
                        requester_port.scheduleDeliveryToRequester(
                            ev.token, now_ps);
                    }
                } else {
                    requester_port.recordObservedEvent(
                        ev.token, NetworkEventKind::Delivered, now_ps);
                    requester.onNetworkEvent(makeDownstreamAttemptEvent(
                        NetworkEventKind::Delivered,
                        ev.token,
                        ev.wqe_id,
                        now_ps));
                }
                continue;
            }

            if (requester.progress(now_ps) != 0) {
                moved = true;
            }
            std::vector<CompletionEntry> batch = requester.pollCompletionQueue(
                std::numeric_limits<std::size_t>::max(), now_ps);
            if (!batch.empty()) {
                moved = true;
                jct_ps = now_ps;
                completions.insert(
                    completions.end(), batch.begin(), batch.end());
            }

            if (!moved) {
                break;
            }
        }

        if (!requester.hasPendingPhysicalWork()
            && !responder.hasPendingPhysicalWork()
            && !requester_port.hasInflight()
            && pending_drains.empty()) {
            break;
        }
        const std::optional<Picoseconds> next_ps = earlierTime(
            earlierTime(requester.nextEventTime(), responder.nextEventTime()),
            requester_port.nextEventTime());
        if (!next_ps.has_value() || *next_ps <= now_ps) {
            throw std::logic_error(
                "coupled RX cell stalled with pending work");
        }
        now_ps = *next_ps;
    }

    requester.validateInvariants();
    responder.validateInvariants();

    const RnicRxPipeline* resp_rx = responder.rxPipeline();
    const std::uint64_t resp_pkts_admitted = resp_rx != nullptr
        ? resp_rx->counters().packets_admitted
        : unattributed_packets;
    const std::uint64_t resp_wire_admitted = resp_rx != nullptr
        ? resp_rx->counters().wire_bytes_admitted
        : unattributed_wire_bytes;
    const std::uint64_t resp_high_water = resp_rx != nullptr
        ? resp_rx->counters().ingress_high_watermark_bytes
        : 0;
    const std::uint64_t resp_final_occ =
        (resp_rx != nullptr
         && spec.service_mode == RnicRxServiceMode::SerializedPacketBeats)
        ? resp_rx->ingressOccupancyBytes()
        : 0;
    const bool resp_pending_service =
        resp_rx != nullptr ? resp_rx->hasPendingService() : false;

    const auto& records = requester.records();
    const auto& auth_counters = authority.counters();
    const auto& dev_counters = requester.counters();

    std::ostringstream json;
    json << "{"
         << "\"cell_family\":\"rx_serialized\","
         << "\"payload_bytes\":" << spec.payload_bytes << ","
         << "\"link_rate_gbps\":" << spec.link_rate_gbps << ","
         << "\"doorbell_service_ps\":" << spec.doorbell_service_ps << ","
         << "\"authority\":{"
         << "\"mode\":\"structural\","
         << "\"native_session_constructed\":"
         << auth_counters.native_session_constructed << ","
         << "\"native_posts\":" << auth_counters.native_posts << ","
         << "\"legacy_ledger_constructed\":"
         << auth_counters.legacy_ledger_constructed << ","
         << "\"legacy_posts\":0,"
         << "\"legacy_mutations\":" << auth_counters.legacy_mutations
         << "},"
         << "\"device\":{"
         << "\"counters\":{"
         << "\"posted_wqes\":" << dev_counters.posted_wqes << ","
         << "\"network_accepted\":" << dev_counters.network_accepted << ","
         << "\"network_delivered\":" << dev_counters.network_delivered << ","
         << "\"network_dropped\":" << dev_counters.network_dropped
         << "},"
         << "\"has_pending_physical_work\":"
         << (requester.hasPendingPhysicalWork() ? "true" : "false") << ","
         << "\"occupied_sq_entries\":" << requester.occupiedSqEntries() << ","
         << "\"completion_queue_depth\":" << requester.completionQueueDepth()
         << ","
         << "\"unpublished_wqes\":" << requester.unpublishedWqeCount() << ","
         << "\"fatal\":" << (requester.fatal() ? "true" : "false")
         << "},"
         << "\"rx_service_evidence\":{"
         << "\"cell_id\":\"" << spec.cell_id << "\","
         << "\"mode\":\""
         << (spec.rx_enabled
                     && spec.service_mode
                         == RnicRxServiceMode::SerializedPacketBeats
                 ? "serialized_packet_beats"
                 : "fluid")
         << "\","
         << "\"effective_hardware_sha256\":\""
         << required(resp_cfg_rec.hardware_config_sha256, "hardware_sha256")
         << "\","
         << "\"session_config\":" << renderRnicSessionConfigJson(resp_cfg_rec)
         << ","
         << "\"declared_service\":";
    if (spec.rx_enabled
        && spec.service_mode == RnicRxServiceMode::SerializedPacketBeats) {
        json << "{"
             << "\"beat_bytes\":" << spec.beat_bytes << ","
             << "\"drain_bps\":" << spec.drain_bps << ","
             << "\"ingress_bytes\":" << spec.ingress_bytes << ","
             << "\"mode\":\"serialized_packet_beats\","
             << "\"period_ps\":" << spec.period_ps << ","
             << "\"phase_ps\":" << spec.phase_ps << ","
             << "\"ready_semantics\":\"continuously_ready\","
             << "\"token_capacity_bytes\":" << spec.token_capacity_bytes
             << "}";
    } else {
        json << "null";
    }
    json << ","
         << "\"mtu_bytes\":" << spec.mtu_bytes << ","
         << "\"one_way_wire_ps\":" << spec.one_way_wire_ps << ","
         << "\"cqe_write_service_ps\":" << spec.cqe_write_service_ps << ","
         << "\"total_service_beat_events\":" << total_beat_events << ","
         << "\"responder_packets_admitted\":" << resp_pkts_admitted << ","
         << "\"responder_wire_bytes_admitted\":" << resp_wire_admitted << ","
         << "\"responder_high_watermark_bytes\":" << resp_high_water << ","
         << "\"responder_final_occupancy_bytes\":" << resp_final_occ << ","
         << "\"responder_has_pending_service\":"
         << (resp_pending_service ? "true" : "false") << ","
         << "\"wqe_timelines\":[";
    for (std::size_t ordinal = 0; ordinal < records.size(); ++ordinal) {
        if (ordinal != 0) {
            json << ",";
        }
        const WqeRecord& rec = records[ordinal];
        const WqeRxServiceStats& stats = wqe_stats.at(rec.wqe_id);
        const Picoseconds first_rx =
            required(stats.first_rx_at_ps, "first_rx_at_ps");
        const Picoseconds last_rx =
            required(stats.last_rx_at_ps, "last_rx_at_ps");
        const Picoseconds first_debit =
            required(stats.first_service_debit_ps, "first_service_debit_ps");
        const Picoseconds last_debit =
            required(stats.last_service_debit_ps, "last_service_debit_ps");
        json << "{"
             << "\"ordinal\":" << ordinal << ","
             << "\"wqe_id\":" << rec.wqe_id << ","
             << "\"first_rx_at_ps\":" << first_rx << ","
             << "\"last_rx_at_ps\":" << last_rx << ","
             << "\"first_service_debit_ps\":" << first_debit << ","
             << "\"last_service_debit_ps\":" << last_debit << ","
             << "\"rx_service_drain_span_ps\":" << (last_debit - first_rx)
             << ","
             << "\"service_beat_events\":" << stats.service_beat_events
             << "}";
    }
    json << "]},"
         << "\"port\":{\"issued\":[";
    for (std::size_t idx = 0; idx < records.size(); ++idx) {
        if (idx != 0) {
            json << ",";
        }
        const WqeRecord& rec = records[idx];
        json << "{\"token\":" << required(rec.network_token, "network_token")
             << ",\"wqe_id\":" << rec.wqe_id
             << ",\"accepted_at_ps\":"
             << required(
                    rec.timeline.network_accepted_at_ps,
                    "network_accepted_at_ps")
             << ",\"port_tx_at_ps\":"
             << required(rec.timeline.first_packet_at_ps, "first_packet_at_ps")
             << ",\"payload_bytes\":" << rec.request.payload_bytes << "}";
    }
    json << "],\"terminals\":[";
    for (std::size_t idx = 0; idx < records.size(); ++idx) {
        if (idx != 0) {
            json << ",";
        }
        const WqeRecord& rec = records[idx];
        json << "{\"token\":" << required(rec.network_token, "network_token")
             << ",\"wqe_id\":" << rec.wqe_id
             << ",\"kind\":\"delivered\""
             << ",\"at_ps\":"
             << required(
                    rec.timeline.network_outcome_at_ps,
                    "network_outcome_at_ps")
             << "}";
    }
    json << "],\"live_tokens\":[],\"packet_events\":[";
    const auto& evs = requester_port.events();
    for (std::size_t idx = 0; idx < evs.size(); ++idx) {
        if (idx != 0) {
            json << ",";
        }
        const RecordedPacketEvent& ev = evs[idx];
        const NetworkToken extent_token =
            required(requester.wqe(ev.wqe_id).network_token, "extent_token");
        json << "{\"attempt_token\":" << ev.attempt_token
             << ",\"extent_token\":" << extent_token
             << ",\"wqe_id\":" << ev.wqe_id
             << ",\"event_kind\":\"" << packetEventKindName(ev.kind) << "\""
             << ",\"event_time_ps\":" << ev.event_time_ps
             << ",\"extent_index\":0"
             << ",\"packet_index\":" << ev.packet_index
             << ",\"transmission_attempt\":" << ev.transmission_attempt
             << ",\"payload_offset_bytes\":" << ev.payload_offset_bytes
             << ",\"payload_bytes\":" << ev.payload_bytes
             << ",\"wire_bytes\":" << ev.wire_bytes
             << ",\"packet_kind\":\"" << packetKindName(ev.packet_kind)
             << "\"}";
    }
    json << "]},\"wqes\":[";
    for (std::size_t ordinal = 0; ordinal < records.size(); ++ordinal) {
        if (ordinal != 0) {
            json << ",";
        }
        const WqeRecord& rec = records[ordinal];
        const WqeRxServiceStats& stats = wqe_stats.at(rec.wqe_id);
        json << "{\"ordinal\":" << ordinal
             << ",\"wqe_id\":" << rec.wqe_id
             << ",\"eligible_at_ps\":"
             << required(rec.timeline.admitted_at_ps, "admitted_at_ps")
             << ",\"network_accepted_at_ps\":"
             << required(
                    rec.timeline.network_accepted_at_ps,
                    "network_accepted_at_ps")
             << ",\"port_tx_at_ps\":"
             << required(rec.timeline.first_packet_at_ps, "first_packet_at_ps")
             << ",\"terminal_kind\":\"delivered\""
             << ",\"terminal_at_ps\":"
             << required(
                    rec.timeline.network_outcome_at_ps,
                    "network_outcome_at_ps")
             << ",\"cqe_status\":\""
             << completionStatusName(
                    required(rec.completion_status, "completion_status"))
             << "\""
             << ",\"cqe_visible_at_ps\":"
             << required(rec.timeline.cqe_visible_at_ps, "cqe_visible_at_ps")
             << ",\"polled_at_ps\":"
             << required(rec.timeline.polled_at_ps, "polled_at_ps")
             << ",\"first_packet_at_ps\":"
             << required(rec.timeline.first_packet_at_ps, "first_packet_at_ps")
             << ",\"last_packet_at_ps\":"
             << required(rec.timeline.last_packet_at_ps, "last_packet_at_ps")
             << ",\"first_rx_at_ps\":"
             << required(stats.first_rx_at_ps, "first_rx_at_ps")
             << ",\"last_rx_at_ps\":"
             << required(stats.last_rx_at_ps, "last_rx_at_ps")
             << "}";
    }
    json << "],\"cqe_order\":[";
    for (std::size_t idx = 0; idx < completions.size(); ++idx) {
        if (idx != 0) {
            json << ",";
        }
        json << completions[idx].wqe_id;
    }
    json << "],\"jct_ps\":" << jct_ps << "}";
    return json.str();
}

std::string renderSessionConfigRecordForSpec(
    const std::string& session_id,
    const RxCellSpec& spec) {
    simllm::rnic::testing::FakeV2NetworkConfig port_cfg;
    port_cfg.link_bps = spec.link_rate_gbps * UINT64_C(1000000000);
    simllm::rnic::testing::FakeV2NetworkPort port(port_cfg);
    RnicDeviceAttachments att;
    att.network_port = &port;
    RnicDevice nic(buildEndpointConfig(spec, kResponderQpn, kResponderSource), att);
    const RnicSessionConfigRecord rec = makeStructuralSessionConfigRecord(
        session_id, "rnic-rx-service-projection", nic);
    return renderRnicSessionConfigJson(rec);
}

int runNativeRefusalChecks() {
    int passed = 0;
    auto expect_invalid = [&passed](const auto& fn, const char* label) {
        bool caught = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            caught = true;
        } catch (const std::overflow_error&) {
            caught = true;
        }
        if (!caught) {
            throw std::logic_error(
                std::string("expected native refusal did not fire: ") + label);
        }
        ++passed;
    };

    // R4a: receive pipeline enabled with network disabled.
    expect_invalid(
        []() {
            RnicDeviceConfig cfg;
            cfg.network.enabled = false;
            cfg.network.receive.enabled = true;
            cfg.network.receive.drain_bps = UINT64_C(160000000000);
            cfg.network.receive.service.mode =
                RnicRxServiceMode::SerializedPacketBeats;
            cfg.network.receive.service.beat_bytes = 64;
            cfg.network.receive.service.period_ps = 5000;
            cfg.network.receive.service.phase_ps = 2500;
            cfg.network.receive.service.token_capacity_bytes = 4224;
            RnicDevice nic(cfg);
        },
        "disabled_network_with_receive_service");

    // R4b: receive pipeline enabled on ABI v1 / unpacketized network.
    expect_invalid(
        []() {
            simllm::rnic::testing::FakeNetworkPort v1_port(64, 1000);
            RnicDeviceConfig cfg;
            cfg.network.enabled = true;
            cfg.network.abi_version = kNetworkPortAbiVersionV1;
            cfg.network.packetization.enabled = false;
            cfg.network.receive.enabled = true;
            cfg.network.receive.drain_bps = UINT64_C(160000000000);
            cfg.network.receive.service.mode =
                RnicRxServiceMode::SerializedPacketBeats;
            cfg.network.receive.service.beat_bytes = 64;
            cfg.network.receive.service.period_ps = 5000;
            cfg.network.receive.service.phase_ps = 2500;
            cfg.network.receive.service.token_capacity_bytes = 4224;
            RnicDeviceAttachments att;
            att.network_port = &v1_port;
            RnicDevice nic(cfg, att);
        },
        "abi1_unpacketized_with_receive_service");

    // R3 native: phase_ps >= period_ps.
    expect_invalid(
        []() {
            simllm::rnic::testing::FakeV2NetworkConfig pcfg;
            simllm::rnic::testing::FakeV2NetworkPort v2_port(pcfg);
            RnicDeviceConfig cfg;
            cfg.network.enabled = true;
            cfg.network.abi_version = kNetworkPortAbiVersionV2;
            cfg.network.packetization.enabled = true;
            cfg.network.receive.enabled = true;
            cfg.network.receive.drain_bps = UINT64_C(160000000000);
            cfg.network.receive.service.mode =
                RnicRxServiceMode::SerializedPacketBeats;
            cfg.network.receive.service.beat_bytes = 64;
            cfg.network.receive.service.period_ps = 5000;
            cfg.network.receive.service.phase_ps = 5000;
            cfg.network.receive.service.token_capacity_bytes = 4224;
            RnicDeviceAttachments att;
            att.network_port = &v2_port;
            RnicDevice nic(cfg, att);
        },
        "native_phase_ge_period");

    return passed;
}

void writeObservations(const std::string& out_path) {
    if (runNativeRefusalChecks() != 3) {
        throw std::logic_error("native refusal checks did not complete");
    }

    std::vector<RxCellSpec> specs;

    // E1: absent selection (Fluid vs disabled receive) matching rnic_live_v1 ABI-v2 4096 B cells.
    for (const std::uint64_t rate : {UINT64_C(200), UINT64_C(400)}) {
        for (const Picoseconds db : {Picoseconds{0}, Picoseconds{1000}}) {
            for (const bool rx_on : {false, true}) {
                RxCellSpec s;
                s.cell_id = "e1_" + std::string(rx_on ? "fluid" : "norx")
                    + "_r" + std::to_string(rate)
                    + "_d" + std::to_string(db);
                s.payload_bytes = 4096;
                s.mtu_bytes = 4096;
                s.wqe_count = 1;
                s.link_rate_gbps = rate;
                s.doorbell_service_ps = db;
                s.one_way_wire_ps = 0;
                s.cqe_write_service_ps = 0;
                s.rx_enabled = rx_on;
                s.service_mode = RnicRxServiceMode::Fluid;
                s.drain_bps = rx_on ? UINT64_C(160000000000) : 0;
                s.ingress_bytes = rx_on ? 262016 : 0;
                specs.push_back(s);
            }
        }
    }

    const std::vector<std::pair<std::string, std::uint64_t>> rates{
        {"40g", UINT64_C(40000000000)},
        {"96p6g", UINT64_C(96600000000)},
        {"160g", UINT64_C(160000000000)},
    };

    // E3: single 85 B wire packet (payload 21 B, MTU 4096 B) 2 x 3 width x rate.
    for (const std::uint64_t w : {UINT64_C(64), UINT64_C(128)}) {
        for (const auto& [r_tag, r_bps] : rates) {
            RxCellSpec s;
            s.cell_id = "e3_w" + std::to_string(w) + "_" + r_tag;
            s.payload_bytes = 21;
            s.mtu_bytes = 4096;
            s.wqe_count = 1;
            s.beat_bytes = w;
            s.drain_bps = r_bps;
            specs.push_back(s);
        }
    }

    // E4: token capacity binding separation (payload 4032 B = 4096 B wire).
    for (const std::uint64_t cap : {UINT64_C(4224), UINT64_C(128)}) {
        RxCellSpec s;
        s.cell_id = "e4_cap" + std::to_string(cap);
        s.payload_bytes = 4032;
        s.mtu_bytes = 4096;
        s.wqe_count = 1;
        s.beat_bytes = 128;
        s.drain_bps = UINT64_C(160000000000);
        s.token_capacity_bytes = cap;
        specs.push_back(s);
    }

    // E5 and B4: 2-WQE FIFO 16-packet cells (Fluid control, W=128 160G, W=64 160G).
    {
        RxCellSpec fluid2;
        fluid2.cell_id = "e5_b4_fifo2_fluid";
        fluid2.payload_bytes = 336;
        fluid2.mtu_bytes = 21;
        fluid2.wqe_count = 2;
        fluid2.rx_enabled = true;
        fluid2.service_mode = RnicRxServiceMode::Fluid;
        fluid2.drain_bps = UINT64_C(160000000000);
        fluid2.ingress_bytes = 262016;
        specs.push_back(fluid2);

        for (const std::uint64_t w : {UINT64_C(128), UINT64_C(64)}) {
            RxCellSpec s;
            s.cell_id = "e5_b4_fifo2_w" + std::to_string(w) + "_160g";
            s.payload_bytes = 336;
            s.mtu_bytes = 21;
            s.wqe_count = 2;
            s.beat_bytes = w;
            s.drain_bps = UINT64_C(160000000000);
            specs.push_back(s);
        }
    }

    // B1: 16-packet 85 B wire message (payload 336 B, MTU 21 B) 2 x 3 width x rate.
    for (const std::uint64_t w : {UINT64_C(64), UINT64_C(128)}) {
        for (const auto& [r_tag, r_bps] : rates) {
            RxCellSpec s;
            s.cell_id = "b1_w" + std::to_string(w) + "_" + r_tag;
            s.payload_bytes = 336;
            s.mtu_bytes = 21;
            s.wqe_count = 1;
            s.beat_bytes = w;
            s.drain_bps = r_bps;
            specs.push_back(s);
        }
    }

    // B2: period = 10000 ps cells (period = 5000 ps shares b1_w64_160g and b1_w128_160g).
    for (const std::uint64_t w : {UINT64_C(64), UINT64_C(128)}) {
        RxCellSpec s;
        s.cell_id = "b2_t10000_w" + std::to_string(w);
        s.payload_bytes = 336;
        s.mtu_bytes = 21;
        s.wqe_count = 1;
        s.beat_bytes = w;
        s.period_ps = 10000;
        s.phase_ps = 2500;
        s.drain_bps = UINT64_C(160000000000);
        specs.push_back(s);
    }

    // B3: sub-period phase sweep {1250, 2500, 3750, 0} ps on single 85 B wire packet.
    for (const Picoseconds ph :
         {Picoseconds{1250}, Picoseconds{2500}, Picoseconds{3750}, Picoseconds{0}}) {
        RxCellSpec s;
        s.cell_id = "b3_phase_" + std::to_string(ph);
        s.payload_bytes = 21;
        s.mtu_bytes = 4096;
        s.wqe_count = 1;
        s.beat_bytes = 128;
        s.period_ps = 5000;
        s.phase_ps = ph;
        s.drain_bps = UINT64_C(160000000000);
        specs.push_back(s);
    }

    // Hash records for E2 (baseline + 6 single-axis perturbations + Fluid + disabled-RX).
    RxCellSpec base_hash;
    base_hash.cell_id = "hash_baseline";
    std::vector<std::pair<std::string, RxCellSpec>> hash_specs;
    {
        RxCellSpec no_rx = base_hash;
        no_rx.rx_enabled = false;
        no_rx.service_mode = RnicRxServiceMode::Fluid;
        no_rx.drain_bps = 0;
        no_rx.ingress_bytes = 0;
        hash_specs.emplace_back("disabled_rx", no_rx);

        RxCellSpec fl = base_hash;
        fl.service_mode = RnicRxServiceMode::Fluid;
        hash_specs.emplace_back("fluid_rx", fl);

        hash_specs.emplace_back("baseline", base_hash);

        RxCellSpec p_beat = base_hash;
        p_beat.beat_bytes = 128;
        hash_specs.emplace_back("beat_bytes_128", p_beat);

        RxCellSpec p_period = base_hash;
        p_period.period_ps = 10000;
        hash_specs.emplace_back("period_ps_10000", p_period);

        RxCellSpec p_phase = base_hash;
        p_phase.phase_ps = 1250;
        hash_specs.emplace_back("phase_ps_1250", p_phase);

        RxCellSpec p_cap = base_hash;
        p_cap.token_capacity_bytes = 128;
        hash_specs.emplace_back("token_capacity_bytes_128", p_cap);

        RxCellSpec p_drain = base_hash;
        p_drain.drain_bps = UINT64_C(96600000000);
        hash_specs.emplace_back("drain_bps_96p6g", p_drain);

        RxCellSpec p_ing = base_hash;
        p_ing.ingress_bytes = 16384;
        hash_specs.emplace_back("ingress_bytes_16384", p_ing);
    }

    std::ostringstream doc;
    doc << "{"
        << "\"schema\":\"simllm-rnic-rx-service-observations-v1\","
        << "\"factory\":\"htsim\","
        << "\"network_abi_version\":2,"
        << "\"cells\":[";
    for (std::size_t idx = 0; idx < specs.size(); ++idx) {
        if (idx != 0) {
            doc << ",";
        }
        doc << renderCellJson(specs[idx]);
    }
    doc << "],\"hash_records\":{";
    for (std::size_t idx = 0; idx < hash_specs.size(); ++idx) {
        if (idx != 0) {
            doc << ",";
        }
        doc << "\"" << hash_specs[idx].first << "\":"
            << renderSessionConfigRecordForSpec(
                   "e2-" + hash_specs[idx].first, hash_specs[idx].second);
    }
    doc << "}}\n";

    std::ofstream output(out_path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error(
            "cannot open observations output file: " + out_path);
    }
    const std::string text = doc.str();
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!output.good()) {
        throw std::runtime_error(
            "failed writing observations output file: " + out_path);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--observations") {
            writeObservations(argv[2]);
            return 0;
        }
        std::cerr << "usage: " << argv[0] << " --observations OUTPUT.json\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "rx_service_projection_probe error: " << error.what()
                  << '\n';
        return 1;
    }
}
