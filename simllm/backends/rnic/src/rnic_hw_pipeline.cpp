#include "simllm/rnic/rnic_hw_pipeline.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <utility>

namespace simllm::rnic {
namespace {

std::uint64_t nextSplitMix64(std::uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

Picoseconds bitsToDurationPs(std::uint64_t bits, std::uint64_t rate_bps) {
    if (bits == 0) {
        return 0;
    }
    if (rate_bps == 0) {
        throw std::invalid_argument("RNIC hardware pipeline rate_bps must be positive");
    }
    const std::uint64_t g = std::gcd<std::uint64_t>(1000000000000ULL, rate_bps);
    const std::uint64_t num_scale = 1000000000000ULL / g;
    const std::uint64_t den_scale = rate_bps / g;
    return (bits * num_scale) / den_scale;
}

Picoseconds bitsToDurationCeilPs(std::uint64_t bits, std::uint64_t rate_bps) {
    if (bits == 0) {
        return 0;
    }
    if (rate_bps == 0) {
        throw std::invalid_argument("RNIC hardware pipeline rate_bps must be positive");
    }
    const std::uint64_t g = std::gcd<std::uint64_t>(1000000000000ULL, rate_bps);
    const std::uint64_t num_scale = 1000000000000ULL / g;
    const std::uint64_t den_scale = rate_bps / g;
    return (bits * num_scale + den_scale - 1ULL) / den_scale;
}

Picoseconds dmaDurationPs(std::uint64_t bytes, Picoseconds dma_ps_per_64b) noexcept {
    if (bytes == 0 || dma_ps_per_64b == 0) {
        return 0;
    }
    const std::uint64_t beats = (bytes + 63ULL) / 64ULL;
    return beats * dma_ps_per_64b;
}

std::uint64_t drainBytesOverInterval(
    Picoseconds elapsed_ps,
    std::uint64_t drain_bps,
    std::uint64_t& remainder_bits_ps) noexcept {
    if (elapsed_ps == 0 || drain_bps == 0) {
        return 0;
    }
    constexpr std::uint64_t kBytePsScale = 8000000000000ULL;
    const std::uint64_t g = std::gcd<std::uint64_t>(kBytePsScale, drain_bps);
    const std::uint64_t scaled_rate = drain_bps / g;
    const std::uint64_t scaled_den = kBytePsScale / g;
    const std::uint64_t total_num = elapsed_ps * scaled_rate + remainder_bits_ps;
    const std::uint64_t drained = total_num / scaled_den;
    remainder_bits_ps = total_num % scaled_den;
    return drained;
}

}  // namespace

std::string hwCqeStatusLabel(HwCqeStatus status) {
    switch (status) {
        case HwCqeStatus::Success:
            return "success";
        case HwCqeStatus::TransportRetryExceeded:
            return "transport_retry_exceeded";
        case HwCqeStatus::RnrRetryExceeded:
            return "rnr_retry_exceeded";
        case HwCqeStatus::FlushedErr:
            return "flushed_err";
    }
    return "unknown";
}

std::string hwQpStateLabel(HwQpLifecycleState state) {
    switch (state) {
        case HwQpLifecycleState::Rts:
            return "rts";
        case HwQpLifecycleState::Err:
            return "err";
    }
    return "unknown";
}

std::string faultBoundaryLabel(FaultBoundary boundary) {
    switch (boundary) {
        case FaultBoundary::None:
            return "";
        case FaultBoundary::TxPipeline:
            return "tx_pipeline";
        case FaultBoundary::WireSwitch:
            return "wire_switch";
        case FaultBoundary::RxPipeline:
            return "rx_pipeline";
    }
    return "";
}

std::string dropEvidenceLabel(DropEvidenceProvenance evidence) {
    switch (evidence) {
        case DropEvidenceProvenance::None:
            return "";
        case DropEvidenceProvenance::Controlled:
            return "controlled";
        case DropEvidenceProvenance::Asserted:
            return "asserted";
        case DropEvidenceProvenance::Observed:
            return "observed";
        case DropEvidenceProvenance::Inferred:
            return "inferred";
    }
    return "";
}

Picoseconds pfcQuantaToDurationPs(std::uint16_t quanta, std::uint64_t wire_bps) {
    if (wire_bps == 0) {
        throw std::invalid_argument("PFC wire_bps must be positive");
    }
    const std::uint64_t bit_times = static_cast<std::uint64_t>(quanta) * 512ULL;
    return bitsToDurationPs(bit_times, wire_bps);
}

void validateFaultInjectorConfig(const FaultInjectorConfig& config) {
    if (config.mode == FaultInjectionMode::Disabled) {
        return;
    }
    if (config.boundary == FaultBoundary::None) {
        throw std::invalid_argument("Enabled fault injector requires a valid boundary");
    }
    if (config.reason.empty()) {
        throw std::invalid_argument("Enabled fault injector requires a non-empty reason");
    }
    if (config.mode == FaultInjectionMode::BernoulliPpm
        && config.drop_ppm > 1000000ULL) {
        throw std::invalid_argument("Bernoulli drop_ppm must not exceed 1000000");
    }
    if (config.mode == FaultInjectionMode::ContiguousBurst
        && config.burst_length == 0) {
        throw std::invalid_argument("Contiguous burst injector requires positive burst_length");
    }
}

void validateFaultRecord(const FaultRecord& record) {
    if (record.boundary == FaultBoundary::None || record.location.empty()) {
        throw std::invalid_argument("FaultRecord requires a non-empty location and boundary");
    }
    if (record.reason.empty()) {
        throw std::invalid_argument("FaultRecord requires a non-empty reason");
    }
    if (record.evidence_class != DropEvidenceProvenance::Controlled
        && record.evidence_class != DropEvidenceProvenance::Asserted
        && record.evidence_class != DropEvidenceProvenance::Inferred) {
        throw std::invalid_argument(
            "FaultRecord evidence_class must be controlled, asserted, or inferred");
    }
    if (record.evidence_label != dropEvidenceLabel(record.evidence_class)) {
        throw std::invalid_argument("FaultRecord evidence_label mismatch");
    }
}

void validateHwPfcPriorityConfig(const HwPfcPriorityConfig& config) {
    if (config.priority > 7U) {
        throw std::invalid_argument("PFC priority index must lie in [0, 7]");
    }
    if (!config.enabled) {
        return;
    }
    if (config.xoff_threshold_bytes == 0
        || config.xon_threshold_bytes >= config.xoff_threshold_bytes) {
        throw std::invalid_argument(
            "PFC XON threshold must be strictly less than positive XOFF threshold");
    }
    if (config.drain_bps == 0) {
        throw std::invalid_argument("PFC enabled priority requires positive drain_bps");
    }
    if (config.pause_quanta == 0) {
        throw std::invalid_argument("PFC enabled priority requires positive pause_quanta");
    }
    if (config.refresh_quanta == 0 || config.refresh_quanta >= config.pause_quanta) {
        throw std::invalid_argument(
            "PFC refresh_quanta must be positive and strictly below pause_quanta");
    }
}

void validateHwEndpointConfig(const HwEndpointConfig& config) {
    if (config.version != kRnicHwPipelineConfigVersion) {
        throw std::invalid_argument("Unsupported HwEndpointConfig version");
    }
    if (config.mtu_bytes == 0 || config.mac_wire_bps == 0) {
        throw std::invalid_argument("HwEndpointConfig requires positive mtu_bytes and mac_wire_bps");
    }
    if (config.data_header_bytes == 0 || config.control_frame_bytes == 0
        || config.atomic_req_bytes == 0 || config.atomic_ack_bytes == 0) {
        throw std::invalid_argument("HwEndpointConfig frame byte sizes must be positive");
    }
    for (const auto& prio_cfg : config.pfc_priorities) {
        validateHwPfcPriorityConfig(prio_cfg);
        if (prio_cfg.enabled && !config.pfc_enabled) {
            throw std::invalid_argument(
                "PFC priority configuration enabled while endpoint pfc_enabled is false");
        }
    }
    if (config.dcqcn_notification.enabled) {
        validateRnicCcNotificationConfig(config.dcqcn_notification);
    }
}

void validateHwQpConfig(const HwQpConfig& config) {
    if (config.qpn == 0 || config.peer_qpn == 0) {
        throw std::invalid_argument("HwQpConfig requires non-zero QPN and peer QPN");
    }
    if (config.priority > 7U) {
        throw std::invalid_argument("HwQpConfig priority must lie in [0, 7]");
    }
    if (config.initial_psn > kPsnMask24) {
        throw std::invalid_argument("HwQpConfig initial_psn exceeds 24-bit PSN range");
    }
    if (config.retry_enabled && config.rto_ps == 0) {
        throw std::invalid_argument("HwQpConfig retry transport requires positive rto_ps");
    }
    if (config.dcqcn_reaction.enabled) {
        validateRnicCcReactionConfig(config.dcqcn_reaction);
    }
}

struct RnicHwTxRxSession::Impl {
    enum class WireFrameKind : std::uint8_t {
        RequesterDataOrReq = 0,
        Ack = 1,
        PsnSeqNak = 2,
        RnrNak = 3,
        ReadResponse = 4,
        AtomicAck = 5,
    };

    struct WindowPacket {
        std::uint64_t wr_id{0};
        HwPipelineOpcode opcode{HwPipelineOpcode::Send};
        bool wr_signaled{true};
        std::uint64_t wr_total_payload_bytes{0};
        std::uint32_t psn{0};
        std::uint64_t payload_bytes{0};
        std::uint64_t wire_bytes{0};
        bool is_first_of_wr{false};
        bool is_last_of_wr{false};
        Picoseconds ready_at_ps{0};
        bool sent_once{false};
        std::uint32_t attempt{0};
        bool acked{false};
    };

    struct ControlOrReplyFrame {
        WireFrameKind kind{WireFrameKind::Ack};
        std::uint32_t src_endpoint{0};
        std::uint32_t src_qpn{0};
        std::uint32_t dst_endpoint{0};
        std::uint32_t dst_qpn{0};
        std::uint64_t wr_id{0};
        HwPipelineOpcode wr_opcode{HwPipelineOpcode::Send};
        bool wr_signaled{true};
        std::uint64_t wr_total_payload_bytes{0};
        std::uint32_t psn{0};
        std::uint64_t payload_bytes{0};
        std::uint64_t wire_bytes{64};
        bool is_last_of_response{true};
        Picoseconds ready_at_ps{0};
    };

    struct PfcPriorityState {
        HwPfcPriorityConfig config{};
        std::uint64_t occupancy_bytes{0};
        std::uint64_t drain_remainder{0};
        Picoseconds last_drain_ps{0};
        bool xoff_active{false};
        std::uint64_t refresh_generation{0};
        std::uint32_t last_sender_endpoint{0};
        bool has_last_sender{false};
    };

    struct EndpointState {
        HwEndpointConfig config{};
        HwEndpointMetrics metrics{};
        Picoseconds mac_busy_until_ps{0};
        std::size_t rr_cursor{0};
        std::vector<std::uint32_t> qp_order{};
        std::deque<ControlOrReplyFrame> reply_queue{};
        std::array<PfcPriorityState, 8> pfc_states{};
        std::uint64_t non_pfc_occupancy_bytes{0};
        std::uint64_t non_pfc_drain_remainder{0};
        Picoseconds non_pfc_last_drain_ps{0};
        std::unique_ptr<RnicCcNotificationPoint> cc_notification{};
    };

    struct QpState {
        HwQpConfig config{};
        HwQpMetrics metrics{};
        std::uint32_t next_tx_psn{0};
        std::uint32_t expected_rx_psn{0};
        bool in_psn_recovery{false};
        Picoseconds rate_ready_at_ps{0};
        std::deque<WindowPacket> window{};
        std::size_t next_send_idx{0};
        std::uint32_t retry_count_used{0};
        std::uint32_t rnr_retry_used{0};
        std::uint64_t rto_generation{0};
        std::unique_ptr<RnicCcReactionPoint> cc_reaction{};
    };

    struct BoundaryInjectorState {
        FaultInjectorConfig config{};
        std::set<std::uint64_t> index_set{};
        std::set<std::uint32_t> first_attempt_psn_set{};
        std::uint64_t rng_state{0};
        std::uint64_t seen_packets{0};
        std::vector<std::uint64_t> dropped_indices{};
    };

    enum class EventKind : std::uint8_t {
        WrPacketize = 0,
        PostReceive = 1,
        MacWake = 2,
        WireFrameArrive = 3,
        PfcFrameArrive = 4,
        PfcRefreshCheck = 5,
        PfcDrainXonCheck = 6,
        CnpArrive = 7,
        RtoExpire = 8,
        CqeVisible = 9,
    };

    struct Event {
        Picoseconds time_ps{0};
        std::uint64_t seq{0};
        EventKind kind{EventKind::MacWake};
        std::uint32_t endpoint_id{0};
        std::uint32_t qpn{0};
        std::uint8_t priority{0};
        std::uint64_t generation{0};
        std::uint32_t count{0};
        HwWorkRequest wr{};
        WindowPacket req_pkt{};
        ControlOrReplyFrame reply_frame{};
        PfcFrameEnvelope pfc_frame{};
        HwCqeRecord cqe{};

        bool operator>(const Event& other) const noexcept {
            if (time_ps != other.time_ps) {
                return time_ps > other.time_ps;
            }
            return seq > other.seq;
        }
    };

    explicit Impl(Picoseconds default_wire_ps)
        : default_wire_delay_ps_(default_wire_ps) {}

    Picoseconds default_wire_delay_ps_{500};
    Picoseconds now_ps_{0};
    std::uint64_t next_event_seq_{1};
    std::map<std::uint32_t, EndpointState> endpoints_;
    std::map<std::pair<std::uint32_t, std::uint32_t>, QpState> qps_;
    std::map<std::pair<std::uint32_t, std::uint32_t>, Picoseconds> link_delays_;
    std::map<FaultBoundary, BoundaryInjectorState> injectors_;
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events_;
    std::vector<HwCqeRecord> cqes_;
    std::vector<FaultRecord> faults_;
    std::vector<PfcFrameEnvelope> pfc_frames_;
    std::vector<std::uint64_t> empty_indices_;

    void pushEvent(Event ev) {
        ev.seq = next_event_seq_++;
        events_.push(std::move(ev));
    }

    Picoseconds wireDelay(std::uint32_t src, std::uint32_t dst) const {
        const auto it = link_delays_.find(std::make_pair(src, dst));
        if (it != link_delays_.end()) {
            return it->second;
        }
        return default_wire_delay_ps_;
    }

    EndpointState& requireEndpoint(std::uint32_t endpoint_id) {
        const auto it = endpoints_.find(endpoint_id);
        if (it == endpoints_.end()) {
            throw std::invalid_argument("Unknown endpoint_id in RnicHwTxRxSession");
        }
        return it->second;
    }

    const EndpointState& requireEndpoint(std::uint32_t endpoint_id) const {
        const auto it = endpoints_.find(endpoint_id);
        if (it == endpoints_.end()) {
            throw std::invalid_argument("Unknown endpoint_id in RnicHwTxRxSession");
        }
        return it->second;
    }

    QpState& requireQp(std::uint32_t endpoint_id, std::uint32_t qpn) {
        const auto it = qps_.find(std::make_pair(endpoint_id, qpn));
        if (it == qps_.end()) {
            throw std::invalid_argument("Unknown (endpoint_id, qpn) in RnicHwTxRxSession");
        }
        return it->second;
    }

    const QpState& requireQp(std::uint32_t endpoint_id, std::uint32_t qpn) const {
        const auto it = qps_.find(std::make_pair(endpoint_id, qpn));
        if (it == qps_.end()) {
            throw std::invalid_argument("Unknown (endpoint_id, qpn) in RnicHwTxRxSession");
        }
        return it->second;
    }

    void recordFault(
        Picoseconds ts_ps,
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::uint32_t psn,
        std::uint64_t boundary_pkt_idx,
        FaultBoundary boundary,
        const std::string& reason,
        DropEvidenceProvenance evidence) {
        FaultRecord rec;
        rec.timestamp_ps = ts_ps;
        rec.endpoint = endpoint;
        rec.qpn = qpn;
        rec.psn = psn;
        rec.boundary_packet_index = boundary_pkt_idx;
        rec.boundary = boundary;
        rec.location = faultBoundaryLabel(boundary);
        rec.reason = reason;
        rec.evidence_class = evidence;
        rec.evidence_label = dropEvidenceLabel(evidence);
        validateFaultRecord(rec);
        faults_.push_back(std::move(rec));
    }

    bool evaluateFaultInjector(
        FaultBoundary boundary,
        Picoseconds ts_ps,
        std::uint32_t endpoint,
        std::uint32_t qpn,
        const WindowPacket& pkt) {
        const auto it = injectors_.find(boundary);
        if (it == injectors_.end()
            || it->second.config.mode == FaultInjectionMode::Disabled) {
            return false;
        }
        auto& state = it->second;
        const std::uint64_t idx = state.seen_packets++;
        bool drop = false;
        switch (state.config.mode) {
            case FaultInjectionMode::Disabled:
                break;
            case FaultInjectionMode::DeterministicIndices:
                drop = state.index_set.count(idx) > 0;
                break;
            case FaultInjectionMode::BernoulliPpm: {
                const std::uint64_t draw = nextSplitMix64(state.rng_state) % 1000000ULL;
                if (state.config.drop_ppm == 0) {
                    drop = false;
                } else if (state.config.drop_ppm >= 1000000ULL) {
                    drop = true;
                } else {
                    drop = draw < state.config.drop_ppm;
                }
                break;
            }
            case FaultInjectionMode::ContiguousBurst:
                drop = (idx >= state.config.burst_start_index)
                    && (idx < state.config.burst_start_index + state.config.burst_length);
                break;
            case FaultInjectionMode::DeterministicFirstAttemptPsns:
                drop = (pkt.attempt == 0)
                    && (state.first_attempt_psn_set.count(pkt.psn) > 0);
                break;
        }
        if (drop) {
            state.dropped_indices.push_back(idx);
            recordFault(
                ts_ps,
                endpoint,
                qpn,
                pkt.psn,
                idx,
                boundary,
                state.config.reason,
                DropEvidenceProvenance::Controlled);
        }
        return drop;
    }

    std::uint64_t effectiveQpRateBps(QpState& qp, Picoseconds now_ps) {
        std::uint64_t rate = qp.config.wire_bps_per_qp;
        if (qp.cc_reaction) {
            qp.cc_reaction->progress(now_ps);
            const std::uint64_t cc_rate = qp.cc_reaction->rateBps();
            qp.metrics.current_rate_bps = cc_rate;
            rate = (rate == 0) ? cc_rate : std::min(rate, cc_rate);
        }
        return rate;
    }

    void scheduleMacWakeAt(std::uint32_t endpoint_id, Picoseconds wake_ps) {
        Event ev;
        ev.time_ps = wake_ps;
        ev.kind = EventKind::MacWake;
        ev.endpoint_id = endpoint_id;
        pushEvent(std::move(ev));
    }

    void scheduleCqe(
        std::uint64_t wr_id,
        std::uint32_t endpoint_id,
        std::uint32_t qpn,
        HwPipelineOpcode opcode,
        HwCqeStatus status,
        bool is_responder,
        std::uint64_t byte_len,
        Picoseconds visible_at_ps) {
        Event ev;
        ev.time_ps = visible_at_ps;
        ev.kind = EventKind::CqeVisible;
        ev.cqe.wr_id = wr_id;
        ev.cqe.endpoint_id = endpoint_id;
        ev.cqe.qpn = qpn;
        ev.cqe.opcode = opcode;
        ev.cqe.status = status;
        ev.cqe.is_responder = is_responder;
        ev.cqe.byte_len = byte_len;
        ev.cqe.visible_at_ps = visible_at_ps;
        pushEvent(std::move(ev));
    }

    void armRto(QpState& qp, Picoseconds base_ps) {
        if (!qp.config.retry_enabled || qp.window.empty()) {
            return;
        }
        ++qp.rto_generation;
        Event ev;
        ev.time_ps = base_ps + qp.config.rto_ps;
        ev.kind = EventKind::RtoExpire;
        ev.endpoint_id = qp.config.endpoint_id;
        ev.qpn = qp.config.qpn;
        ev.generation = qp.rto_generation;
        pushEvent(std::move(ev));
    }

    void drainEndpointNonPfc(EndpointState& ep, Picoseconds now_ps) {
        if (ep.config.non_pfc_rx_buffer_bytes == 0
            || ep.config.non_pfc_rx_drain_bps == 0
            || now_ps <= ep.non_pfc_last_drain_ps) {
            ep.non_pfc_last_drain_ps = std::max(ep.non_pfc_last_drain_ps, now_ps);
            return;
        }
        const Picoseconds elapsed = now_ps - ep.non_pfc_last_drain_ps;
        ep.non_pfc_last_drain_ps = now_ps;
        const std::uint64_t drained = drainBytesOverInterval(
            elapsed, ep.config.non_pfc_rx_drain_bps, ep.non_pfc_drain_remainder);
        if (drained >= ep.non_pfc_occupancy_bytes) {
            ep.non_pfc_occupancy_bytes = 0;
            ep.non_pfc_drain_remainder = 0;
        } else {
            ep.non_pfc_occupancy_bytes -= drained;
        }
    }

    void emitInternalPfcFrame(
        EndpointState& rx_ep,
        std::uint32_t dst_endpoint,
        std::uint8_t priority,
        std::uint16_t quanta,
        bool is_refresh,
        Picoseconds now_ps) {
        const Picoseconds w_ps = wireDelay(rx_ep.config.endpoint_id, dst_endpoint);
        PfcFrameEnvelope frame;
        frame.emitted_at_ps = now_ps;
        frame.delivered_at_ps = now_ps + w_ps;
        frame.src_endpoint = rx_ep.config.endpoint_id;
        frame.dst_endpoint = dst_endpoint;
        frame.ethertype = kPfcEthertype;
        frame.opcode = kPfcOpcode;
        frame.class_enable_vec = static_cast<std::uint16_t>(1U << priority);
        frame.class_quanta[priority] = quanta;
        frame.wire_frame_bytes = kPfcFrameWireBytes;
        frame.is_refresh = is_refresh;
        pfc_frames_.push_back(frame);

        if (quanta == 0) {
            ++rx_ep.metrics.xon_frames_emitted;
        } else if (is_refresh) {
            ++rx_ep.metrics.xoff_refreshes_emitted;
        } else {
            ++rx_ep.metrics.xoff_frames_emitted;
        }

        Event ev;
        ev.time_ps = frame.delivered_at_ps;
        ev.kind = EventKind::PfcFrameArrive;
        ev.endpoint_id = dst_endpoint;
        ev.pfc_frame = frame;
        pushEvent(std::move(ev));
    }

    void schedulePfcXonCheck(EndpointState& rx_ep, std::uint8_t priority, Picoseconds now_ps) {
        auto& pstate = rx_ep.pfc_states[priority];
        if (!pstate.config.enabled || !pstate.xoff_active) {
            return;
        }
        if (pstate.occupancy_bytes < pstate.config.xon_threshold_bytes) {
            Event ev;
            ev.time_ps = now_ps;
            ev.kind = EventKind::PfcDrainXonCheck;
            ev.endpoint_id = rx_ep.config.endpoint_id;
            ev.priority = priority;
            pushEvent(std::move(ev));
            return;
        }
        const std::uint64_t bytes_to_clear =
            (pstate.occupancy_bytes - pstate.config.xon_threshold_bytes) + 1ULL;
        const Picoseconds drain_ps =
            bitsToDurationCeilPs(bytes_to_clear * 8ULL, pstate.config.drain_bps);
        Event ev;
        ev.time_ps = now_ps + std::max<Picoseconds>(1, drain_ps);
        ev.kind = EventKind::PfcDrainXonCheck;
        ev.endpoint_id = rx_ep.config.endpoint_id;
        ev.priority = priority;
        pushEvent(std::move(ev));
    }

    void drainPfcPriority(EndpointState& rx_ep, std::uint8_t priority, Picoseconds now_ps) {
        auto& pstate = rx_ep.pfc_states[priority];
        if (!pstate.config.enabled || now_ps <= pstate.last_drain_ps) {
            pstate.last_drain_ps = std::max(pstate.last_drain_ps, now_ps);
            return;
        }
        const Picoseconds elapsed = now_ps - pstate.last_drain_ps;
        pstate.last_drain_ps = now_ps;
        const std::uint64_t drained = drainBytesOverInterval(
            elapsed, pstate.config.drain_bps, pstate.drain_remainder);
        if (drained >= pstate.occupancy_bytes) {
            pstate.occupancy_bytes = 0;
            pstate.drain_remainder = 0;
        } else {
            pstate.occupancy_bytes -= drained;
        }
        if (pstate.xoff_active
            && pstate.occupancy_bytes < pstate.config.xon_threshold_bytes) {
            pstate.xoff_active = false;
            ++pstate.refresh_generation;
            if (pstate.has_last_sender) {
                emitInternalPfcFrame(
                    rx_ep,
                    pstate.last_sender_endpoint,
                    priority,
                    0,
                    false,
                    now_ps);
            }
        }
    }

    void tryScheduleMac(std::uint32_t endpoint_id, Picoseconds now_ps) {
        auto& ep = requireEndpoint(endpoint_id);
        if (now_ps < ep.mac_busy_until_ps) {
            return;
        }

        std::optional<Picoseconds> earliest_future;
        auto noteFuture = [&](Picoseconds candidate) {
            if (!earliest_future || candidate < *earliest_future) {
                earliest_future = candidate;
            }
        };

        // 1. Check ready responder control/reply frames first (FIFO).
        if (!ep.reply_queue.empty()) {
            const auto& front = ep.reply_queue.front();
            if (front.ready_at_ps <= now_ps) {
                ControlOrReplyFrame frame = ep.reply_queue.front();
                ep.reply_queue.pop_front();
                const Picoseconds ser_ps = bitsToDurationPs(
                    frame.wire_bytes * 8ULL, ep.config.mac_wire_bps);
                const Picoseconds tx_done_ps = now_ps + ser_ps;
                ep.mac_busy_until_ps = tx_done_ps;
                ++ep.metrics.mac_packets_serialized;
                ep.metrics.mac_wire_bytes_serialized += frame.wire_bytes;
                ep.metrics.last_mac_done_at_ps = tx_done_ps;

                auto& req_qp = requireQp(frame.dst_endpoint, frame.dst_qpn);
                req_qp.metrics.total_wire_bytes += frame.wire_bytes;

                Event arrive;
                arrive.time_ps = tx_done_ps + wireDelay(frame.src_endpoint, frame.dst_endpoint);
                arrive.kind = EventKind::WireFrameArrive;
                arrive.reply_frame = frame;
                pushEvent(std::move(arrive));

                scheduleMacWakeAt(endpoint_id, tx_done_ps);
                return;
            }
            noteFuture(front.ready_at_ps);
        }

        // 2. Round-robin across registered QPs on this endpoint.
        const std::size_t n_qps = ep.qp_order.size();
        for (std::size_t offset = 0; offset < n_qps; ++offset) {
            const std::size_t idx = (ep.rr_cursor + offset) % n_qps;
            const std::uint32_t qpn = ep.qp_order[idx];
            auto& qp = requireQp(endpoint_id, qpn);
            if (qp.metrics.state != HwQpLifecycleState::Rts) {
                continue;
            }
            if (qp.next_send_idx >= qp.window.size()) {
                continue;
            }
            auto& pkt = qp.window[qp.next_send_idx];
            Picoseconds eligible_ps = std::max(pkt.ready_at_ps, qp.rate_ready_at_ps);
            if (ep.config.pfc_enabled
                && ep.metrics.pfc_paused_until_ps[qp.config.priority] > now_ps) {
                eligible_ps = std::max(
                    eligible_ps,
                    ep.metrics.pfc_paused_until_ps[qp.config.priority]);
            }
            if (eligible_ps > now_ps) {
                noteFuture(eligible_ps);
                continue;
            }

            // Grant MAC to this QP.
            ep.rr_cursor = (idx + 1U) % n_qps;
            ep.metrics.mac_grant_qpn_sequence.push_back(qpn);

            const Picoseconds ser_ps = bitsToDurationPs(
                pkt.wire_bytes * 8ULL, ep.config.mac_wire_bps);
            const Picoseconds tx_done_ps = now_ps + ser_ps;
            ep.mac_busy_until_ps = tx_done_ps;
            ++ep.metrics.mac_packets_serialized;
            ep.metrics.mac_wire_bytes_serialized += pkt.wire_bytes;
            ep.metrics.last_mac_done_at_ps = tx_done_ps;

            const std::uint64_t qp_rate = effectiveQpRateBps(qp, now_ps);
            if (qp_rate > 0) {
                qp.rate_ready_at_ps = now_ps + bitsToDurationPs(pkt.wire_bytes * 8ULL, qp_rate);
            }

            if (pkt.sent_once) {
                ++pkt.attempt;
                ++qp.metrics.retransmitted_packets;
            } else {
                pkt.sent_once = true;
                pkt.attempt = 0;
                ++qp.metrics.packets_sent;
            }
            qp.metrics.total_wire_bytes += pkt.wire_bytes;

            WindowPacket sent_copy = pkt;
            ++qp.next_send_idx;

            armRto(qp, tx_done_ps);
            scheduleMacWakeAt(endpoint_id, tx_done_ps);

            // Boundary 1: TX pipeline fault injector.
            if (evaluateFaultInjector(
                    FaultBoundary::TxPipeline,
                    tx_done_ps,
                    endpoint_id,
                    qpn,
                    sent_copy)) {
                return;
            }

            // Boundary 2: Wire/switch fault injector.
            const Picoseconds w_ps = wireDelay(endpoint_id, qp.config.peer_endpoint_id);
            if (evaluateFaultInjector(
                    FaultBoundary::WireSwitch,
                    tx_done_ps + (w_ps / 2ULL),
                    endpoint_id,
                    qpn,
                    sent_copy)) {
                return;
            }

            Event arrive;
            arrive.time_ps = tx_done_ps + w_ps;
            arrive.kind = EventKind::WireFrameArrive;
            arrive.endpoint_id = qp.config.peer_endpoint_id;
            arrive.qpn = qp.config.peer_qpn;
            arrive.req_pkt = sent_copy;
            arrive.reply_frame.kind = WireFrameKind::RequesterDataOrReq;
            arrive.reply_frame.src_endpoint = endpoint_id;
            arrive.reply_frame.src_qpn = qpn;
            arrive.reply_frame.dst_endpoint = qp.config.peer_endpoint_id;
            arrive.reply_frame.dst_qpn = qp.config.peer_qpn;
            pushEvent(std::move(arrive));
            return;
        }

        if (earliest_future && *earliest_future > now_ps) {
            scheduleMacWakeAt(endpoint_id, *earliest_future);
        }
    }

    void handleRequesterPacketAtResponder(const Event& ev) {
        const Picoseconds now = ev.time_ps;
        const std::uint32_t src_ep_id = ev.reply_frame.src_endpoint;
        const std::uint32_t src_qpn = ev.reply_frame.src_qpn;
        const std::uint32_t dst_ep_id = ev.reply_frame.dst_endpoint;
        const std::uint32_t dst_qpn = ev.reply_frame.dst_qpn;
        const WindowPacket& pkt = ev.req_pkt;

        auto& dst_ep = requireEndpoint(dst_ep_id);
        auto& resp_qp = requireQp(dst_ep_id, dst_qpn);
        auto& req_qp = requireQp(src_ep_id, src_qpn);
        const std::uint8_t prio = req_qp.config.priority;

        // Boundary 3: RX pipeline fault injector.
        if (evaluateFaultInjector(
                FaultBoundary::RxPipeline,
                now,
                dst_ep_id,
                dst_qpn,
                pkt)) {
            return;
        }

        // Drain ingress buffers up to `now`.
        drainPfcPriority(dst_ep, prio, now);
        drainEndpointNonPfc(dst_ep, now);

        std::uint64_t current_occ = dst_ep.config.pfc_enabled
            && dst_ep.pfc_states[prio].config.enabled
            ? dst_ep.pfc_states[prio].occupancy_bytes
            : dst_ep.non_pfc_occupancy_bytes;

        // DCQCN notification point observes ingress occupancy before admission/drop.
        if (dst_ep.cc_notification) {
            const std::uint64_t observed = current_occ + pkt.wire_bytes;
            if (dst_ep.cc_notification->observe(src_ep_id, src_qpn, observed, now)) {
                ++dst_ep.metrics.cnps_emitted;
                Event cnp_ev;
                cnp_ev.time_ps = now + wireDelay(dst_ep_id, src_ep_id);
                cnp_ev.kind = EventKind::CnpArrive;
                cnp_ev.endpoint_id = src_ep_id;
                cnp_ev.qpn = src_qpn;
                pushEvent(std::move(cnp_ev));
            }
        }

        // PFC priority buffer admission & XOFF/headroom check.
        if (dst_ep.config.pfc_enabled && dst_ep.pfc_states[prio].config.enabled) {
            auto& pstate = dst_ep.pfc_states[prio];
            pstate.last_sender_endpoint = src_ep_id;
            pstate.has_last_sender = true;
            const std::uint64_t cap =
                pstate.config.xoff_threshold_bytes + pstate.config.headroom_bytes;
            if (pstate.occupancy_bytes + pkt.wire_bytes > cap) {
                ++dst_ep.metrics.headroom_drops;
                recordFault(
                    now,
                    dst_ep_id,
                    dst_qpn,
                    pkt.psn,
                    0,
                    FaultBoundary::RxPipeline,
                    "pfc_headroom_overflow",
                    DropEvidenceProvenance::Controlled);
                return;
            }
            pstate.occupancy_bytes += pkt.wire_bytes;
            if (!pstate.xoff_active
                && pstate.occupancy_bytes >= pstate.config.xoff_threshold_bytes) {
                pstate.xoff_active = true;
                ++pstate.refresh_generation;
                emitInternalPfcFrame(
                    dst_ep,
                    src_ep_id,
                    prio,
                    pstate.config.pause_quanta,
                    false,
                    now);

                Event ref_ev;
                ref_ev.time_ps = now + pfcQuantaToDurationPs(
                    pstate.config.refresh_quanta, dst_ep.config.mac_wire_bps);
                ref_ev.kind = EventKind::PfcRefreshCheck;
                ref_ev.endpoint_id = dst_ep_id;
                ref_ev.priority = prio;
                ref_ev.generation = pstate.refresh_generation;
                pushEvent(std::move(ref_ev));
            }
            if (pstate.xoff_active) {
                schedulePfcXonCheck(dst_ep, prio, now);
            }
        } else if (dst_ep.config.non_pfc_rx_buffer_bytes > 0) {
            if (dst_ep.non_pfc_occupancy_bytes + pkt.wire_bytes
                > dst_ep.config.non_pfc_rx_buffer_bytes) {
                ++dst_ep.metrics.rx_buffer_drops;
                recordFault(
                    now,
                    dst_ep_id,
                    dst_qpn,
                    pkt.psn,
                    0,
                    FaultBoundary::RxPipeline,
                    "rx_buffer_overflow",
                    DropEvidenceProvenance::Controlled);
                return;
            }
            dst_ep.non_pfc_occupancy_bytes += pkt.wire_bytes;
        }

        // Sequence validation (24-bit modular PSN).
        const std::uint32_t diff = (pkt.psn - resp_qp.expected_rx_psn) & kPsnMask24;
        if (diff != 0) {
            if (diff >= 0x00800000U) {
                // Duplicate old packet: re-emit cumulative ACK without advancing PSN.
                ControlOrReplyFrame ack;
                ack.kind = WireFrameKind::Ack;
                ack.src_endpoint = dst_ep_id;
                ack.src_qpn = dst_qpn;
                ack.dst_endpoint = src_ep_id;
                ack.dst_qpn = src_qpn;
                ack.psn = resp_qp.expected_rx_psn;
                ack.wire_bytes = dst_ep.config.control_frame_bytes;
                ack.ready_at_ps = now;
                dst_ep.reply_queue.push_back(ack);
                tryScheduleMac(dst_ep_id, now);
                return;
            }
            // Out-of-sequence packet gap.
            if (!resp_qp.in_psn_recovery) {
                resp_qp.in_psn_recovery = true;
                recordFault(
                    now,
                    dst_ep_id,
                    dst_qpn,
                    resp_qp.expected_rx_psn,
                    0,
                    FaultBoundary::RxPipeline,
                    "psn_sequence_gap_nak",
                    DropEvidenceProvenance::Asserted);
                ControlOrReplyFrame nak;
                nak.kind = WireFrameKind::PsnSeqNak;
                nak.src_endpoint = dst_ep_id;
                nak.src_qpn = dst_qpn;
                nak.dst_endpoint = src_ep_id;
                nak.dst_qpn = src_qpn;
                nak.psn = resp_qp.expected_rx_psn;
                nak.wire_bytes = dst_ep.config.control_frame_bytes;
                nak.ready_at_ps = now;
                dst_ep.reply_queue.push_back(nak);
                tryScheduleMac(dst_ep_id, now);
            }
            return;
        }

        // In-sequence packet. For SEND first packet, check posted RQ availability.
        if (pkt.opcode == HwPipelineOpcode::Send && pkt.is_first_of_wr) {
            if (resp_qp.metrics.rq_remaining == 0) {
                recordFault(
                    now,
                    dst_ep_id,
                    dst_qpn,
                    pkt.psn,
                    0,
                    FaultBoundary::RxPipeline,
                    "rnr_empty_rq_nak",
                    DropEvidenceProvenance::Asserted);
                ControlOrReplyFrame rnr;
                rnr.kind = WireFrameKind::RnrNak;
                rnr.src_endpoint = dst_ep_id;
                rnr.src_qpn = dst_qpn;
                rnr.dst_endpoint = src_ep_id;
                rnr.dst_qpn = src_qpn;
                rnr.psn = pkt.psn;
                rnr.wire_bytes = dst_ep.config.control_frame_bytes;
                rnr.ready_at_ps = now;
                dst_ep.reply_queue.push_back(rnr);
                tryScheduleMac(dst_ep_id, now);
                return;
            }
            --resp_qp.metrics.rq_remaining;
            ++resp_qp.metrics.rq_consumed;
            ++req_qp.metrics.rq_consumed;
        }

        resp_qp.in_psn_recovery = false;
        resp_qp.expected_rx_psn = (resp_qp.expected_rx_psn + 1U) & kPsnMask24;

        if (!pkt.is_last_of_wr) {
            if (req_qp.config.retry_enabled
                && (pkt.opcode == HwPipelineOpcode::Send
                    || pkt.opcode == HwPipelineOpcode::RdmaWrite)) {
                ControlOrReplyFrame ack;
                ack.kind = WireFrameKind::Ack;
                ack.src_endpoint = dst_ep_id;
                ack.src_qpn = dst_qpn;
                ack.dst_endpoint = src_ep_id;
                ack.dst_qpn = src_qpn;
                ack.wr_id = pkt.wr_id;
                ack.wr_opcode = pkt.opcode;
                ack.wr_signaled = pkt.wr_signaled;
                ack.wr_total_payload_bytes = pkt.wr_total_payload_bytes;
                ack.psn = resp_qp.expected_rx_psn;
                ack.wire_bytes = dst_ep.config.control_frame_bytes;
                ack.ready_at_ps = now;
                dst_ep.reply_queue.push_back(ack);
                tryScheduleMac(dst_ep_id, now);
            }
            return;
        }

        resp_qp.metrics.last_packet_rx_arrived_ps = now;
        req_qp.metrics.last_packet_rx_arrived_ps = now;

        switch (pkt.opcode) {
            case HwPipelineOpcode::Send: {
                const Picoseconds rx_dma_ps = dmaDurationPs(
                    pkt.wr_total_payload_bytes, dst_ep.config.dma_ps_per_64b);
                resp_qp.metrics.responder_rx_dma_bytes += pkt.wr_total_payload_bytes;
                scheduleCqe(
                    pkt.wr_id,
                    dst_ep_id,
                    dst_qpn,
                    HwPipelineOpcode::Send,
                    HwCqeStatus::Success,
                    true,
                    pkt.wr_total_payload_bytes,
                    now + rx_dma_ps + dst_ep.config.cqe_prod_ps);

                ControlOrReplyFrame ack;
                ack.kind = WireFrameKind::Ack;
                ack.src_endpoint = dst_ep_id;
                ack.src_qpn = dst_qpn;
                ack.dst_endpoint = src_ep_id;
                ack.dst_qpn = src_qpn;
                ack.wr_id = pkt.wr_id;
                ack.wr_opcode = pkt.opcode;
                ack.wr_signaled = pkt.wr_signaled;
                ack.wr_total_payload_bytes = pkt.wr_total_payload_bytes;
                ack.psn = resp_qp.expected_rx_psn;
                ack.wire_bytes = dst_ep.config.control_frame_bytes;
                ack.ready_at_ps = now;
                dst_ep.reply_queue.push_back(ack);
                tryScheduleMac(dst_ep_id, now);
                break;
            }
            case HwPipelineOpcode::RdmaWrite: {
                resp_qp.metrics.responder_rx_dma_bytes += pkt.wr_total_payload_bytes;
                ControlOrReplyFrame ack;
                ack.kind = WireFrameKind::Ack;
                ack.src_endpoint = dst_ep_id;
                ack.src_qpn = dst_qpn;
                ack.dst_endpoint = src_ep_id;
                ack.dst_qpn = src_qpn;
                ack.wr_id = pkt.wr_id;
                ack.wr_opcode = pkt.opcode;
                ack.wr_signaled = pkt.wr_signaled;
                ack.wr_total_payload_bytes = pkt.wr_total_payload_bytes;
                ack.psn = resp_qp.expected_rx_psn;
                ack.wire_bytes = dst_ep.config.control_frame_bytes;
                ack.ready_at_ps = now;
                dst_ep.reply_queue.push_back(ack);
                tryScheduleMac(dst_ep_id, now);
                break;
            }
            case HwPipelineOpcode::RdmaRead: {
                const Picoseconds read_dma_ps = dmaDurationPs(
                    pkt.wr_total_payload_bytes, dst_ep.config.dma_ps_per_64b);
                const std::uint64_t total_bytes = pkt.wr_total_payload_bytes;
                const std::uint64_t mtu = dst_ep.config.mtu_bytes;
                const std::size_t n_resp = total_bytes == 0
                    ? 1U
                    : static_cast<std::size_t>((total_bytes + mtu - 1ULL) / mtu);
                req_qp.metrics.read_response_packets += n_resp;
                std::uint64_t remaining = total_bytes;
                for (std::size_t i = 0; i < n_resp; ++i) {
                    const std::uint64_t chunk = std::min<std::uint64_t>(remaining, mtu);
                    if (remaining >= chunk) {
                        remaining -= chunk;
                    }
                    ControlOrReplyFrame resp;
                    resp.kind = WireFrameKind::ReadResponse;
                    resp.src_endpoint = dst_ep_id;
                    resp.src_qpn = dst_qpn;
                    resp.dst_endpoint = src_ep_id;
                    resp.dst_qpn = src_qpn;
                    resp.wr_id = pkt.wr_id;
                    resp.wr_opcode = HwPipelineOpcode::RdmaRead;
                    resp.wr_signaled = pkt.wr_signaled;
                    resp.wr_total_payload_bytes = total_bytes;
                    resp.psn = resp_qp.expected_rx_psn;
                    resp.payload_bytes = chunk;
                    resp.wire_bytes = chunk + dst_ep.config.data_header_bytes;
                    resp.is_last_of_response = (i + 1U == n_resp);
                    resp.ready_at_ps = now + read_dma_ps;
                    dst_ep.reply_queue.push_back(resp);
                }
                tryScheduleMac(dst_ep_id, now);
                break;
            }
            case HwPipelineOpcode::AtomicFetchAdd: {
                const Picoseconds rmw_ps = dmaDurationPs(8ULL, dst_ep.config.dma_ps_per_64b);
                ControlOrReplyFrame aack;
                aack.kind = WireFrameKind::AtomicAck;
                aack.src_endpoint = dst_ep_id;
                aack.src_qpn = dst_qpn;
                aack.dst_endpoint = src_ep_id;
                aack.dst_qpn = src_qpn;
                aack.wr_id = pkt.wr_id;
                aack.wr_opcode = HwPipelineOpcode::AtomicFetchAdd;
                aack.wr_signaled = pkt.wr_signaled;
                aack.wr_total_payload_bytes = 8ULL;
                aack.psn = resp_qp.expected_rx_psn;
                aack.payload_bytes = 8ULL;
                aack.wire_bytes = dst_ep.config.atomic_ack_bytes;
                aack.is_last_of_response = true;
                aack.ready_at_ps = now + rmw_ps;
                dst_ep.reply_queue.push_back(aack);
                tryScheduleMac(dst_ep_id, now);
                break;
            }
        }
    }

    void retireWindowUpTo(
        EndpointState& req_ep,
        QpState& req_qp,
        std::uint32_t cumulative_expected_psn,
        Picoseconds cqe_base_ps,
        Picoseconds extra_dma_ps) {
        while (!req_qp.window.empty()) {
            const auto& front = req_qp.window.front();
            const std::uint32_t dist =
                (cumulative_expected_psn - front.psn) & kPsnMask24;
            if (dist == 0 || dist >= 0x00800000U) {
                break;
            }
            WindowPacket retired = req_qp.window.front();
            req_qp.window.pop_front();
            if (req_qp.next_send_idx > 0) {
                --req_qp.next_send_idx;
            }
            if (retired.is_last_of_wr && retired.wr_signaled) {
                scheduleCqe(
                    retired.wr_id,
                    req_ep.config.endpoint_id,
                    req_qp.config.qpn,
                    retired.opcode,
                    HwCqeStatus::Success,
                    false,
                    retired.wr_total_payload_bytes,
                    cqe_base_ps + extra_dma_ps + req_ep.config.cqe_prod_ps);
            }
        }
        req_qp.retry_count_used = 0;
        req_qp.rnr_retry_used = 0;
        ++req_qp.rto_generation;
        if (!req_qp.window.empty() && req_qp.next_send_idx > 0) {
            armRto(req_qp, cqe_base_ps);
        }
    }

    void rewindWindowToPsn(
        QpState& req_qp,
        std::uint32_t target_psn,
        Picoseconds ready_at_ps) {
        for (std::size_t i = 0; i < req_qp.window.size(); ++i) {
            if (req_qp.window[i].psn == target_psn) {
                req_qp.next_send_idx = i;
                for (std::size_t j = i; j < req_qp.window.size(); ++j) {
                    req_qp.window[j].ready_at_ps =
                        std::max(req_qp.window[j].ready_at_ps, ready_at_ps);
                }
                return;
            }
        }
        req_qp.next_send_idx = 0;
        for (auto& pkt : req_qp.window) {
            pkt.ready_at_ps = std::max(pkt.ready_at_ps, ready_at_ps);
        }
    }

    void transitionQpToErr(
        EndpointState& req_ep,
        QpState& req_qp,
        HwCqeStatus err_status,
        Picoseconds now_ps) {
        req_qp.metrics.state = HwQpLifecycleState::Err;
        ++req_qp.rto_generation;
        std::set<std::uint64_t> emitted_wrs;
        bool first = true;
        for (const auto& pkt : req_qp.window) {
            if (emitted_wrs.insert(pkt.wr_id).second && pkt.wr_signaled) {
                scheduleCqe(
                    pkt.wr_id,
                    req_ep.config.endpoint_id,
                    req_qp.config.qpn,
                    pkt.opcode,
                    first ? err_status : HwCqeStatus::FlushedErr,
                    false,
                    0,
                    now_ps + req_ep.config.cqe_prod_ps);
                first = false;
            }
        }
        req_qp.window.clear();
        req_qp.next_send_idx = 0;
    }

    void handleReplyFrameAtRequester(const Event& ev) {
        const Picoseconds now = ev.time_ps;
        const auto& frame = ev.reply_frame;
        auto& req_ep = requireEndpoint(frame.dst_endpoint);
        auto& req_qp = requireQp(frame.dst_endpoint, frame.dst_qpn);
        if (req_qp.metrics.state != HwQpLifecycleState::Rts) {
            return;
        }

        switch (frame.kind) {
            case WireFrameKind::RequesterDataOrReq:
                break;
            case WireFrameKind::Ack:
                retireWindowUpTo(req_ep, req_qp, frame.psn, now, 0);
                break;
            case WireFrameKind::ReadResponse:
                if (frame.is_last_of_response) {
                    const Picoseconds rx_dma_ps = dmaDurationPs(
                        frame.wr_total_payload_bytes, req_ep.config.dma_ps_per_64b);
                    retireWindowUpTo(req_ep, req_qp, frame.psn, now, rx_dma_ps);
                }
                break;
            case WireFrameKind::AtomicAck: {
                const Picoseconds rx_dma_ps = dmaDurationPs(
                    8ULL, req_ep.config.dma_ps_per_64b);
                retireWindowUpTo(req_ep, req_qp, frame.psn, now, rx_dma_ps);
                break;
            }
            case WireFrameKind::PsnSeqNak: {
                ++req_qp.metrics.naks_received;
                ++req_qp.rto_generation;
                if (req_qp.retry_count_used >= req_qp.config.max_retry_cnt) {
                    transitionQpToErr(
                        req_ep,
                        req_qp,
                        HwCqeStatus::TransportRetryExceeded,
                        now);
                    return;
                }
                ++req_qp.retry_count_used;
                ++req_qp.metrics.recovery_episodes;
                rewindWindowToPsn(req_qp, frame.psn, now);
                tryScheduleMac(req_ep.config.endpoint_id, now);
                break;
            }
            case WireFrameKind::RnrNak: {
                ++req_qp.metrics.rnr_naks;
                ++req_qp.rto_generation;
                if (req_qp.rnr_retry_used >= req_qp.config.max_rnr_retry) {
                    transitionQpToErr(
                        req_ep,
                        req_qp,
                        HwCqeStatus::RnrRetryExceeded,
                        now);
                    return;
                }
                ++req_qp.rnr_retry_used;
                rewindWindowToPsn(
                    req_qp,
                    frame.psn,
                    now + req_qp.config.rnr_backoff_ps);
                tryScheduleMac(req_ep.config.endpoint_id, now);
                break;
            }
        }
    }

    void applyDeliveredPfcFrame(
        EndpointState& ep,
        const PfcFrameEnvelope& frame,
        Picoseconds now_ps) {
        if (!ep.config.pfc_enabled) {
            throw std::logic_error(
                "Delivered PFC frame to endpoint where pfc_enabled is false");
        }
        if (frame.ethertype != kPfcEthertype
            || frame.opcode != kPfcOpcode
            || frame.wire_frame_bytes != kPfcFrameWireBytes
            || (frame.class_enable_vec & ~0x00FFU) != 0) {
            throw std::invalid_argument("Invalid IEEE 802.1Qbb PFC frame envelope");
        }
        for (std::uint8_t prio = 0; prio < 8U; ++prio) {
            if ((frame.class_enable_vec & (1U << prio)) == 0) {
                continue;
            }
            const std::uint16_t q = frame.class_quanta[prio];
            if (q == 0) {
                ep.metrics.pfc_paused_until_ps[prio] = now_ps;
            } else {
                const Picoseconds dur_ps =
                    pfcQuantaToDurationPs(q, ep.config.mac_wire_bps);
                if (ep.metrics.pfc_paused_until_ps[prio] <= now_ps) {
                    ep.metrics.pfc_last_paused_at_ps[prio] = now_ps;
                }
                ep.metrics.pfc_paused_until_ps[prio] =
                    std::max(ep.metrics.pfc_paused_until_ps[prio], now_ps + dur_ps);
            }
        }
        tryScheduleMac(ep.config.endpoint_id, now_ps);
    }
};

RnicHwTxRxSession::RnicHwTxRxSession(Picoseconds default_wire_delay_ps)
    : impl_(std::make_unique<Impl>(default_wire_delay_ps)) {}

RnicHwTxRxSession::~RnicHwTxRxSession() = default;

void RnicHwTxRxSession::addEndpoint(const HwEndpointConfig& config) {
    validateHwEndpointConfig(config);
    if (impl_->endpoints_.count(config.endpoint_id) > 0) {
        throw std::invalid_argument("Duplicate endpoint_id in RnicHwTxRxSession");
    }
    Impl::EndpointState state;
    state.config = config;
    for (std::uint8_t p = 0; p < 8U; ++p) {
        state.pfc_states[p].config.priority = p;
    }
    for (const auto& pcfg : config.pfc_priorities) {
        state.pfc_states[pcfg.priority].config = pcfg;
    }
    if (config.dcqcn_notification.enabled) {
        state.cc_notification =
            std::make_unique<RnicCcNotificationPoint>(config.dcqcn_notification);
    }
    impl_->endpoints_.emplace(config.endpoint_id, std::move(state));
}

void RnicHwTxRxSession::setLinkWireDelay(
    std::uint32_t src_endpoint,
    std::uint32_t dst_endpoint,
    Picoseconds wire_delay_ps) {
    impl_->link_delays_[std::make_pair(src_endpoint, dst_endpoint)] = wire_delay_ps;
}

void RnicHwTxRxSession::addQp(const HwQpConfig& config) {
    validateHwQpConfig(config);
    auto& ep = impl_->requireEndpoint(config.endpoint_id);
    const auto key = std::make_pair(config.endpoint_id, config.qpn);
    if (impl_->qps_.count(key) > 0) {
        throw std::invalid_argument("Duplicate (endpoint_id, qpn) in RnicHwTxRxSession");
    }
    Impl::QpState qstate;
    qstate.config = config;
    qstate.next_tx_psn = config.initial_psn;
    qstate.expected_rx_psn = config.initial_psn;
    qstate.metrics.rq_remaining = config.initial_rq_posted;
    if (config.dcqcn_reaction.enabled) {
        qstate.cc_reaction =
            std::make_unique<RnicCcReactionPoint>(config.dcqcn_reaction);
        qstate.metrics.current_rate_bps = qstate.cc_reaction->rateBps();
    } else if (config.wire_bps_per_qp > 0) {
        qstate.metrics.current_rate_bps = config.wire_bps_per_qp;
    } else {
        qstate.metrics.current_rate_bps = ep.config.mac_wire_bps;
    }
    ep.qp_order.push_back(config.qpn);
    impl_->qps_.emplace(key, std::move(qstate));
}

void RnicHwTxRxSession::postReceive(
    std::uint32_t endpoint_id,
    std::uint32_t qpn,
    std::uint32_t count,
    Picoseconds post_at_ps) {
    if (count == 0) {
        throw std::invalid_argument("postReceive requires positive count");
    }
    auto& qp = impl_->requireQp(endpoint_id, qpn);
    if (post_at_ps <= impl_->now_ps_) {
        qp.metrics.rq_remaining += count;
        return;
    }
    Impl::Event ev;
    ev.time_ps = post_at_ps;
    ev.kind = Impl::EventKind::PostReceive;
    ev.endpoint_id = endpoint_id;
    ev.qpn = qpn;
    ev.count = count;
    impl_->pushEvent(std::move(ev));
}

void RnicHwTxRxSession::configureFaultInjector(const FaultInjectorConfig& config) {
    validateFaultInjectorConfig(config);
    Impl::BoundaryInjectorState state;
    state.config = config;
    state.index_set.insert(
        config.packet_indices.begin(),
        config.packet_indices.end());
    state.first_attempt_psn_set.insert(
        config.first_attempt_psns.begin(),
        config.first_attempt_psns.end());
    state.rng_state = config.seed;
    impl_->injectors_[config.boundary] = std::move(state);
}

void RnicHwTxRxSession::submitWorkRequest(const HwWorkRequest& wr) {
    auto& ep = impl_->requireEndpoint(wr.endpoint_id);
    auto& qp = impl_->requireQp(wr.endpoint_id, wr.qpn);
    if (qp.metrics.state == HwQpLifecycleState::Err) {
        throw std::logic_error("Cannot submit WQE to QP in ERR state");
    }
    if (wr.opcode == HwPipelineOpcode::AtomicFetchAdd && wr.payload_bytes != 8ULL) {
        throw std::invalid_argument("AtomicFetchAdd requires 8-byte payload_bytes");
    }

    const Picoseconds start_ps = std::max(wr.post_at_ps, impl_->now_ps_);
    Picoseconds tx_dma_ps = 0;
    if (wr.opcode == HwPipelineOpcode::Send
        || wr.opcode == HwPipelineOpcode::RdmaWrite) {
        tx_dma_ps = dmaDurationPs(wr.payload_bytes, ep.config.dma_ps_per_64b);
        qp.metrics.requester_tx_dma_bytes += wr.payload_bytes;
    }

    Impl::Event ev;
    ev.time_ps = start_ps
        + ep.config.wqe_decode_ps
        + ep.config.context_lookup_ps
        + tx_dma_ps;
    ev.kind = Impl::EventKind::WrPacketize;
    ev.endpoint_id = wr.endpoint_id;
    ev.qpn = wr.qpn;
    ev.wr = wr;
    impl_->pushEvent(std::move(ev));
}

void RnicHwTxRxSession::deliverPfcFrame(
    const PfcFrameEnvelope& frame,
    Picoseconds deliver_at_ps) {
    auto& ep = impl_->requireEndpoint(frame.dst_endpoint);
    if (!ep.config.pfc_enabled) {
        throw std::logic_error("Cannot deliver PFC frame when endpoint PFC is disabled");
    }
    if (deliver_at_ps <= impl_->now_ps_) {
        impl_->applyDeliveredPfcFrame(ep, frame, impl_->now_ps_);
        return;
    }
    Impl::Event ev;
    ev.time_ps = deliver_at_ps;
    ev.kind = Impl::EventKind::PfcFrameArrive;
    ev.endpoint_id = frame.dst_endpoint;
    ev.pfc_frame = frame;
    impl_->pushEvent(std::move(ev));
}

void RnicHwTxRxSession::emitPfcPause(
    std::uint32_t src_endpoint,
    std::uint32_t dst_endpoint,
    std::uint8_t priority,
    std::uint16_t quanta,
    Picoseconds emit_at_ps) {
    if (priority > 7U) {
        throw std::invalid_argument("PFC priority index must lie in [0, 7]");
    }
    auto& src_ep = impl_->requireEndpoint(src_endpoint);
    auto& dst_ep = impl_->requireEndpoint(dst_endpoint);
    if (!src_ep.config.pfc_enabled || !dst_ep.config.pfc_enabled) {
        throw std::logic_error("Cannot emit PFC pause when endpoint PFC is disabled");
    }
    impl_->emitInternalPfcFrame(
        src_ep,
        dst_endpoint,
        priority,
        quanta,
        false,
        std::max(emit_at_ps, impl_->now_ps_));
}

void RnicHwTxRxSession::deliverCnp(
    std::uint32_t endpoint_id,
    std::uint32_t qpn,
    Picoseconds deliver_at_ps) {
    auto& qp = impl_->requireQp(endpoint_id, qpn);
    if (!qp.cc_reaction) {
        throw std::logic_error(
            "Cannot deliver CNP when DCQCN reaction adapter is disabled on QP");
    }
    if (deliver_at_ps <= impl_->now_ps_) {
        qp.cc_reaction->onNotification(impl_->now_ps_);
        qp.metrics.cnp_cuts = qp.cc_reaction->counters().rate_cuts;
        qp.metrics.current_rate_bps = qp.cc_reaction->rateBps();
        return;
    }
    Impl::Event ev;
    ev.time_ps = deliver_at_ps;
    ev.kind = Impl::EventKind::CnpArrive;
    ev.endpoint_id = endpoint_id;
    ev.qpn = qpn;
    impl_->pushEvent(std::move(ev));
}

void RnicHwTxRxSession::runUntilQuiescent(Picoseconds max_time_ps) {
    while (!impl_->events_.empty()) {
        Impl::Event ev = impl_->events_.top();
        if (ev.time_ps > max_time_ps) {
            break;
        }
        impl_->events_.pop();
        impl_->now_ps_ = ev.time_ps;

        switch (ev.kind) {
            case Impl::EventKind::WrPacketize: {
                auto& ep = impl_->requireEndpoint(ev.endpoint_id);
                auto& qp = impl_->requireQp(ev.endpoint_id, ev.qpn);
                if (qp.metrics.state != HwQpLifecycleState::Rts) {
                    break;
                }
                const auto& wr = ev.wr;
                if (wr.opcode == HwPipelineOpcode::Send
                    || wr.opcode == HwPipelineOpcode::RdmaWrite) {
                    const std::uint64_t mtu = ep.config.mtu_bytes;
                    const std::size_t n_pkts = wr.payload_bytes == 0
                        ? 1U
                        : static_cast<std::size_t>((wr.payload_bytes + mtu - 1ULL) / mtu);
                    std::uint64_t rem = wr.payload_bytes;
                    for (std::size_t i = 0; i < n_pkts; ++i) {
                        const std::uint64_t chunk = std::min<std::uint64_t>(rem, mtu);
                        if (rem >= chunk) {
                            rem -= chunk;
                        }
                        Impl::WindowPacket pkt;
                        pkt.wr_id = wr.wr_id;
                        pkt.opcode = wr.opcode;
                        pkt.wr_signaled = wr.signaled;
                        pkt.wr_total_payload_bytes = wr.payload_bytes;
                        pkt.psn = qp.next_tx_psn;
                        qp.next_tx_psn = (qp.next_tx_psn + 1U) & kPsnMask24;
                        pkt.payload_bytes = chunk;
                        pkt.wire_bytes = chunk + ep.config.data_header_bytes;
                        pkt.is_first_of_wr = (i == 0);
                        pkt.is_last_of_wr = (i + 1U == n_pkts);
                        pkt.ready_at_ps = ev.time_ps;
                        qp.window.push_back(pkt);
                    }
                } else if (wr.opcode == HwPipelineOpcode::RdmaRead) {
                    Impl::WindowPacket pkt;
                    pkt.wr_id = wr.wr_id;
                    pkt.opcode = HwPipelineOpcode::RdmaRead;
                    pkt.wr_signaled = wr.signaled;
                    pkt.wr_total_payload_bytes = wr.payload_bytes;
                    pkt.psn = qp.next_tx_psn;
                    qp.next_tx_psn = (qp.next_tx_psn + 1U) & kPsnMask24;
                    pkt.payload_bytes = 0;
                    pkt.wire_bytes = ep.config.control_frame_bytes;
                    pkt.is_first_of_wr = true;
                    pkt.is_last_of_wr = true;
                    pkt.ready_at_ps = ev.time_ps;
                    qp.window.push_back(pkt);
                } else if (wr.opcode == HwPipelineOpcode::AtomicFetchAdd) {
                    Impl::WindowPacket pkt;
                    pkt.wr_id = wr.wr_id;
                    pkt.opcode = HwPipelineOpcode::AtomicFetchAdd;
                    pkt.wr_signaled = wr.signaled;
                    pkt.wr_total_payload_bytes = 8ULL;
                    pkt.psn = qp.next_tx_psn;
                    qp.next_tx_psn = (qp.next_tx_psn + 1U) & kPsnMask24;
                    pkt.payload_bytes = 8ULL;
                    pkt.wire_bytes = ep.config.atomic_req_bytes;
                    pkt.is_first_of_wr = true;
                    pkt.is_last_of_wr = true;
                    pkt.ready_at_ps = ev.time_ps;
                    qp.window.push_back(pkt);
                }
                impl_->tryScheduleMac(ev.endpoint_id, ev.time_ps);
                break;
            }
            case Impl::EventKind::PostReceive: {
                auto& qp = impl_->requireQp(ev.endpoint_id, ev.qpn);
                qp.metrics.rq_remaining += ev.count;
                break;
            }
            case Impl::EventKind::MacWake:
                impl_->tryScheduleMac(ev.endpoint_id, ev.time_ps);
                break;
            case Impl::EventKind::WireFrameArrive:
                if (ev.reply_frame.kind == Impl::WireFrameKind::RequesterDataOrReq) {
                    impl_->handleRequesterPacketAtResponder(ev);
                } else {
                    impl_->handleReplyFrameAtRequester(ev);
                }
                break;
            case Impl::EventKind::PfcFrameArrive: {
                auto& ep = impl_->requireEndpoint(ev.endpoint_id);
                impl_->applyDeliveredPfcFrame(ep, ev.pfc_frame, ev.time_ps);
                break;
            }
            case Impl::EventKind::PfcRefreshCheck: {
                auto& ep = impl_->requireEndpoint(ev.endpoint_id);
                impl_->drainPfcPriority(ep, ev.priority, ev.time_ps);
                auto& pstate = ep.pfc_states[ev.priority];
                if (pstate.xoff_active
                    && ev.generation == pstate.refresh_generation
                    && pstate.occupancy_bytes >= pstate.config.xon_threshold_bytes
                    && pstate.has_last_sender) {
                    impl_->emitInternalPfcFrame(
                        ep,
                        pstate.last_sender_endpoint,
                        ev.priority,
                        pstate.config.pause_quanta,
                        true,
                        ev.time_ps);

                    Impl::Event next_ref;
                    next_ref.time_ps = ev.time_ps + pfcQuantaToDurationPs(
                        pstate.config.refresh_quanta, ep.config.mac_wire_bps);
                    next_ref.kind = Impl::EventKind::PfcRefreshCheck;
                    next_ref.endpoint_id = ev.endpoint_id;
                    next_ref.priority = ev.priority;
                    next_ref.generation = pstate.refresh_generation;
                    impl_->pushEvent(std::move(next_ref));

                    impl_->schedulePfcXonCheck(ep, ev.priority, ev.time_ps);
                }
                break;
            }
            case Impl::EventKind::PfcDrainXonCheck: {
                auto& ep = impl_->requireEndpoint(ev.endpoint_id);
                impl_->drainPfcPriority(ep, ev.priority, ev.time_ps);
                if (ep.pfc_states[ev.priority].xoff_active) {
                    impl_->schedulePfcXonCheck(ep, ev.priority, ev.time_ps);
                }
                break;
            }
            case Impl::EventKind::CnpArrive: {
                auto& qp = impl_->requireQp(ev.endpoint_id, ev.qpn);
                if (qp.cc_reaction) {
                    qp.cc_reaction->onNotification(ev.time_ps);
                    qp.metrics.cnp_cuts = qp.cc_reaction->counters().rate_cuts;
                    qp.metrics.current_rate_bps = qp.cc_reaction->rateBps();
                }
                break;
            }
            case Impl::EventKind::RtoExpire: {
                auto& ep = impl_->requireEndpoint(ev.endpoint_id);
                auto& qp = impl_->requireQp(ev.endpoint_id, ev.qpn);
                if (qp.metrics.state != HwQpLifecycleState::Rts
                    || ev.generation != qp.rto_generation
                    || qp.window.empty()) {
                    break;
                }
                ++qp.metrics.timeouts;
                impl_->recordFault(
                    ev.time_ps,
                    ev.endpoint_id,
                    ev.qpn,
                    qp.window.front().psn,
                    0,
                    FaultBoundary::TxPipeline,
                    "rto_ack_timeout",
                    DropEvidenceProvenance::Inferred);
                if (qp.retry_count_used >= qp.config.max_retry_cnt) {
                    impl_->transitionQpToErr(
                        ep,
                        qp,
                        HwCqeStatus::TransportRetryExceeded,
                        ev.time_ps);
                    break;
                }
                ++qp.retry_count_used;
                ++qp.metrics.recovery_episodes;
                impl_->rewindWindowToPsn(qp, qp.window.front().psn, ev.time_ps);
                impl_->tryScheduleMac(ev.endpoint_id, ev.time_ps);
                break;
            }
            case Impl::EventKind::CqeVisible:
                impl_->cqes_.push_back(ev.cqe);
                break;
        }
    }
    validateInvariants();
}

HwQpMetrics RnicHwTxRxSession::qpMetrics(
    std::uint32_t endpoint_id,
    std::uint32_t qpn) const {
    return impl_->requireQp(endpoint_id, qpn).metrics;
}

HwEndpointMetrics RnicHwTxRxSession::endpointMetrics(
    std::uint32_t endpoint_id) const {
    return impl_->requireEndpoint(endpoint_id).metrics;
}

const std::vector<HwCqeRecord>& RnicHwTxRxSession::cqes() const noexcept {
    return impl_->cqes_;
}

std::vector<HwCqeRecord> RnicHwTxRxSession::endpointCqes(
    std::uint32_t endpoint_id,
    bool responder_only,
    bool requester_only) const {
    std::vector<HwCqeRecord> out;
    for (const auto& c : impl_->cqes_) {
        if (c.endpoint_id != endpoint_id) {
            continue;
        }
        if (responder_only && !c.is_responder) {
            continue;
        }
        if (requester_only && c.is_responder) {
            continue;
        }
        out.push_back(c);
    }
    return out;
}

const std::vector<FaultRecord>& RnicHwTxRxSession::faults() const noexcept {
    return impl_->faults_;
}

const std::vector<PfcFrameEnvelope>& RnicHwTxRxSession::pfcFrames() const noexcept {
    return impl_->pfc_frames_;
}

const std::vector<std::uint64_t>& RnicHwTxRxSession::droppedIndicesAt(
    FaultBoundary boundary) const {
    const auto it = impl_->injectors_.find(boundary);
    if (it == impl_->injectors_.end()) {
        return impl_->empty_indices_;
    }
    return it->second.dropped_indices;
}

void RnicHwTxRxSession::validateInvariants() const {
    for (const auto& fault : impl_->faults_) {
        validateFaultRecord(fault);
    }
    for (const auto& pfc : impl_->pfc_frames_) {
        if (pfc.ethertype != kPfcEthertype
            || pfc.opcode != kPfcOpcode
            || pfc.wire_frame_bytes != kPfcFrameWireBytes) {
            throw std::logic_error("PFC frame envelope invariant violated");
        }
    }
}

}  // namespace simllm::rnic
