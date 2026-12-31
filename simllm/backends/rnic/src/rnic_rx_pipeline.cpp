#include "simllm/rnic/rnic_rx_pipeline.h"
#include "simllm/rnic/rnic_rx_extensions.h"

#include <algorithm>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "simllm/rnic/rnic_hw_profile.h"

namespace simllm::rnic {
namespace {

constexpr std::uint64_t kPicosecondsPerSecond = 1000000000000ULL;
constexpr std::uint64_t kAckWireBytes = 64;
constexpr std::uint64_t kByteCreditDenominator = 8 * kPicosecondsPerSecond;

std::uint64_t ceilDivide(std::uint64_t numerator, std::uint64_t denominator) {
    return numerator / denominator + (numerator % denominator != 0 ? 1 : 0);
}
// A RoCEv2 congestion notification packet is one BTH plus its padding on the
// wire, which is the same envelope an acknowledgement occupies.
constexpr std::uint64_t kCnpWireBytes = 64;
constexpr std::uint32_t kAethMsnMask = 0x00FFFFFFu;

struct RxQpExtState {
    std::uint32_t msn{0};
    bool rq_bound_in_flight{false};
    bool rnr_waiting{false};
    bool has_pending_ack{false};
    std::uint32_t pending_ack_psn{0};
    std::uint32_t pending_ack_msn{0};
    std::uint32_t pending_ack_run{0};
    Picoseconds pending_ack_depart_ps{0};
};

struct RxCallContext {
    bool active{false};
    std::uint8_t roce_opcode{kRocev2OpcodeSend};
    std::uint32_t packet_index{0};
    RnicRxExtendedVerdict verdict;
};

struct RxPipelineExtensionState {
    RnicRxRefinementConfig config;
    std::map<std::pair<std::uint32_t, std::uint32_t>, RxQpExtState> qps;
    std::map<std::uint32_t, std::uint64_t> rq_credits;
    std::deque<RnicRxExtendedVerdict> deferred_replies;
    RxCallContext call_ctx;
};

std::mutex& rxExtMutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<const RnicRxPipeline*, RxPipelineExtensionState>& rxExtMap() {
    static std::map<const RnicRxPipeline*, RxPipelineExtensionState> state;
    return state;
}

std::optional<Picoseconds> earlierTime(
    std::optional<Picoseconds> lhs,
    std::optional<Picoseconds> rhs) noexcept {
    if (!lhs.has_value()) {
        return rhs;
    }
    if (!rhs.has_value()) {
        return lhs;
    }
    return std::min(*lhs, *rhs);
}

std::optional<Picoseconds> earliestPendingCoalescedAckPs(
    const RnicRxPipeline* pipeline) noexcept {
    std::lock_guard<std::mutex> lock(rxExtMutex());
    const auto& map = rxExtMap();
    const auto it = map.find(pipeline);
    if (it == map.end()
        || (it->second.config.flags & kRnicRxRefineAckCoalescing) == 0) {
        return std::nullopt;
    }
    std::optional<Picoseconds> best;
    for (const auto& entry : it->second.qps) {
        if (entry.second.has_pending_ack) {
            if (!best.has_value()
                || entry.second.pending_ack_depart_ps < *best) {
                best = entry.second.pending_ack_depart_ps;
            }
        }
    }
    return best;
}

std::size_t flushExpiredCoalescedAcksLocked(
    RxPipelineExtensionState& ext,
    Picoseconds now_ps,
    std::uint64_t occupancy_bytes) {
    if ((ext.config.flags & kRnicRxRefineAckCoalescing) == 0) {
        return 0;
    }
    std::size_t flushed = 0;
    for (auto& entry : ext.qps) {
        RxQpExtState& qpe = entry.second;
        if (qpe.has_pending_ack && qpe.pending_ack_depart_ps <= now_ps) {
            RnicRxExtendedVerdict reply;
            reply.base.outcome = RnicRxOutcome::Delivered;
            reply.base.has_reply = true;
            reply.base.reply_kind = NetworkPacketKind::Ack;
            reply.base.reply_psn = qpe.pending_ack_psn;
            reply.base.reply_wire_bytes = kAckWireBytes;
            reply.base.ingress_occupancy_bytes = occupancy_bytes;
            reply.reply_msn = (ext.config.flags & kRnicRxRefineAckMsn) != 0
                ? qpe.pending_ack_msn
                : 0u;
            reply.reply_departed_at_ps = qpe.pending_ack_depart_ps;
            ext.deferred_replies.push_back(reply);
            qpe.has_pending_ack = false;
            qpe.pending_ack_run = 0;
            ++flushed;
        }
    }
    return flushed;
}

bool isWriteCompletionOpcode(std::uint8_t opcode) noexcept {
    return opcode == kRocev2OpcodeRdmaWrite
        || opcode == kRocev2OpcodeRdmaWriteWithImm;
}

}  // namespace

void setRnicRxPipelineRefinements(
    RnicRxPipeline& pipeline,
    const RnicRxRefinementConfig& config) {
    if (config.flags > kRnicRxRefineAll) {
        throw std::invalid_argument(
            "unsupported RNIC receive refinement flag bits");
    }
    if ((config.flags & kRnicRxRefineAckCoalescing) != 0
        && config.ack_coalesce_max_packets == 0) {
        throw std::invalid_argument(
            "RNIC ACK coalescing requires a positive max packet run");
    }
    std::lock_guard<std::mutex> lock(rxExtMutex());
    rxExtMap()[&pipeline].config = config;
}

RnicRxRefinementConfig rnicRxPipelineRefinements(
    const RnicRxPipeline& pipeline) noexcept {
    std::lock_guard<std::mutex> lock(rxExtMutex());
    const auto& map = rxExtMap();
    const auto it = map.find(&pipeline);
    return it != map.end() ? it->second.config : RnicRxRefinementConfig{};
}

void postRnicRxPipelineRecvCredits(
    RnicRxPipeline& pipeline,
    std::uint32_t qpn,
    std::uint64_t count) {
    if (qpn == 0 || count == 0) {
        throw std::invalid_argument(
            "RNIC responder post_recv requires nonzero qpn and count");
    }
    std::lock_guard<std::mutex> lock(rxExtMutex());
    std::uint64_t& slot = rxExtMap()[&pipeline].rq_credits[qpn];
    if (count > std::numeric_limits<std::uint64_t>::max() - slot) {
        throw std::overflow_error("RNIC responder RQ credit count overflow");
    }
    slot += count;
}

std::uint64_t rnicRxPipelineRecvCreditsAvailable(
    const RnicRxPipeline& pipeline,
    std::uint32_t qpn) noexcept {
    std::lock_guard<std::mutex> lock(rxExtMutex());
    const auto& map = rxExtMap();
    const auto it = map.find(&pipeline);
    if (it == map.end()) {
        return 0;
    }
    const auto qit = it->second.rq_credits.find(qpn);
    return qit != it->second.rq_credits.end() ? qit->second : 0;
}

RnicRxExtendedVerdict onRnicRxPipelinePacketExtended(
    RnicRxPipeline& pipeline,
    const RnicRxPacket& packet,
    std::uint8_t roce_opcode,
    std::uint32_t packet_index,
    Picoseconds now_ps) {
    if (roce_opcode > kRocev2OpcodeUdSendWithImm) {
        throw std::invalid_argument("unsupported RNIC receive RoCEv2 opcode");
    }
    const bool is_ud_opcode = (roce_opcode == kRocev2OpcodeUdSend
                               || roce_opcode == kRocev2OpcodeUdSendWithImm);
    const bool is_ud_service =
        (packet.service == RnicTransportService::Unreliable);
    if (is_ud_opcode != is_ud_service) {
        throw std::invalid_argument(
            "RNIC receive opcode disagrees with transport service");
    }
    {
        std::lock_guard<std::mutex> lock(rxExtMutex());
        RxCallContext& ctx = rxExtMap()[&pipeline].call_ctx;
        ctx.active = true;
        ctx.roce_opcode = roce_opcode;
        ctx.packet_index = packet_index;
        ctx.verdict = RnicRxExtendedVerdict{};
    }
    try {
        const RnicRxResult base = pipeline.onPacket(packet, now_ps);
        std::lock_guard<std::mutex> lock(rxExtMutex());
        RxCallContext& ctx = rxExtMap()[&pipeline].call_ctx;
        RnicRxExtendedVerdict out = ctx.verdict;
        out.base = base;
        ctx.active = false;
        return out;
    } catch (...) {
        std::lock_guard<std::mutex> lock(rxExtMutex());
        rxExtMap()[&pipeline].call_ctx.active = false;
        throw;
    }
}

bool popRnicRxPipelineDeferredReply(
    RnicRxPipeline& pipeline,
    RnicRxExtendedVerdict* out_reply) {
    if (out_reply == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(rxExtMutex());
    auto& map = rxExtMap();
    const auto it = map.find(&pipeline);
    if (it == map.end() || it->second.deferred_replies.empty()) {
        return false;
    }
    *out_reply = it->second.deferred_replies.front();
    it->second.deferred_replies.pop_front();
    return true;
}

void clearRnicRxPipelineExtensions(
    const RnicRxPipeline& pipeline) noexcept {
    std::lock_guard<std::mutex> lock(rxExtMutex());
    rxExtMap().erase(&pipeline);
}

bool rnicNicCountersMonotone(
    const RnicNicCounters& earlier,
    const RnicNicCounters& later) noexcept {
    return later.packet_seq_err >= earlier.packet_seq_err
        && later.roce_adp_retrans >= earlier.roce_adp_retrans
        && later.roce_slow_restart_cnps >= earlier.roce_slow_restart_cnps
        && later.local_ack_timeout_err >= earlier.local_ack_timeout_err
        && later.rp_cnp_handled >= earlier.rp_cnp_handled
        && later.rp_cnp_ignored >= earlier.rp_cnp_ignored
        && later.out_of_sequence >= earlier.out_of_sequence
        && later.duplicate_request >= earlier.duplicate_request
        && later.rx_discards_phy >= earlier.rx_discards_phy
        && later.rx_prio0_discards >= earlier.rx_prio0_discards
        && later.tx_pause_ctrl_phy >= earlier.tx_pause_ctrl_phy
        && later.tx_global_pause >= earlier.tx_global_pause
        && later.np_cnp_sent >= earlier.np_cnp_sent
        && later.rx_write_requests >= earlier.rx_write_requests
        && later.rx_packets_phy >= earlier.rx_packets_phy
        && later.rx_bytes_phy >= earlier.rx_bytes_phy
        && later.tx_packets_phy >= earlier.tx_packets_phy
        && later.tx_bytes_phy >= earlier.tx_bytes_phy
        && later.np_ecn_marked_roce_packets
            >= earlier.np_ecn_marked_roce_packets
        && later.rx_pause_ctrl_phy >= earlier.rx_pause_ctrl_phy
        && later.rx_global_pause >= earlier.rx_global_pause
        && later.rx_out_of_buffer >= earlier.rx_out_of_buffer
        && later.outbound_pci_stalled_rd >= earlier.outbound_pci_stalled_rd
        && later.outbound_pci_stalled_wr >= earlier.outbound_pci_stalled_wr;
}

void validateRnicRxPipelineConfig(const RnicRxPipelineConfig& config) {
    if (config.version != kRnicRxPipelineConfigVersion) {
        throw std::invalid_argument(
            "unsupported RNIC receive pipeline config version");
    }
    if (!config.enabled) {
        throw std::invalid_argument(
            "RNIC receive pipeline config is not enabled");
    }
    if (config.ingress_bytes != 0 && config.drain_bps == 0) {
        throw std::invalid_argument(
            "a bounded RNIC ingress buffer needs a positive drain rate");
    }
    const RnicRxServiceConfig& service = config.service;
    if (service.version != kRnicRxServiceConfigVersion
        || service.ready != RnicRxReadySemantics::ContinuouslyReady) {
        throw std::invalid_argument("unsupported RNIC receive service configuration");
    }
    if (service.mode == RnicRxServiceMode::Fluid) {
        if (service.beat_bytes != 0 || service.period_ps != 0
            || service.phase_ps != 0 || service.token_capacity_bytes != 0) {
            throw std::invalid_argument("fluid receive service has no beat geometry");
        }
    } else if (service.mode == RnicRxServiceMode::SerializedPacketBeats) {
        if (service.beat_bytes == 0 || service.period_ps == 0
            || service.phase_ps >= service.period_ps || config.drain_bps == 0
            || service.token_capacity_bytes < service.beat_bytes) {
            throw std::invalid_argument("invalid RNIC serialized receive geometry");
        }
        const auto maximum = std::numeric_limits<std::uint64_t>::max();
        if (service.token_capacity_bytes > maximum / kByteCreditDenominator) {
            throw std::overflow_error("RNIC receive token capacity overflow");
        }
        const auto cap = service.token_capacity_bytes * kByteCreditDenominator;
        if (config.drain_bps > (maximum - cap) / service.period_ps) {
            throw std::overflow_error("RNIC receive clock refill overflow");
        }
    } else {
        throw std::invalid_argument("unknown RNIC receive service mode");
    }
    if (config.pause_discard_interval == 0) {
        throw std::invalid_argument(
            "RNIC ingress pause interval must be positive");
    }
    if (config.notification.enabled) {
        validateRnicCcNotificationConfig(config.notification);
        if (config.ingress_bytes != 0
            && config.notification.threshold_bytes > config.ingress_bytes) {
            throw std::invalid_argument(
                "an RNIC notification threshold above the ingress buffer can "
                "never be reached");
        }
    }
}

bool RnicRxPipeline::RateGate::admits(Picoseconds now_ps) const noexcept {
    return rate == 0 || now_ps >= free_at_ps;
}

void RnicRxPipeline::RateGate::charge(
    Picoseconds now_ps,
    std::uint64_t units) {
    if (rate == 0 || units == 0) {
        return;
    }
    if (units > std::numeric_limits<std::uint64_t>::max()
            / kPicosecondsPerSecond) {
        throw std::overflow_error("RNIC receive rate gate unit overflow");
    }
    const std::uint64_t scaled = units * kPicosecondsPerSecond;
    if (scaled > std::numeric_limits<std::uint64_t>::max() - remainder) {
        throw std::overflow_error("RNIC receive rate gate remainder overflow");
    }
    const std::uint64_t numerator = scaled + remainder;
    remainder = numerator % rate;
    const Picoseconds delay = numerator / rate;
    // A virtual clock, not a dead time. The gate charges from where it last
    // was, so an offer that does not divide the ceiling still averages out to
    // the ceiling instead of quantizing down to the next whole divisor. One
    // packet of credit is the most it may carry back from an idle stretch, so
    // a long silence cannot be spent as a burst.
    const Picoseconds floor_ps = now_ps > delay ? now_ps - delay : 0;
    Picoseconds base = std::max(free_at_ps, floor_ps);
    if (base > std::numeric_limits<Picoseconds>::max() - delay) {
        throw std::overflow_error("RNIC receive rate gate timestamp overflow");
    }
    free_at_ps = base + delay;
}

RnicRxPipeline::RnicRxPipeline(RnicRxPipelineConfig config)
    : config_(std::move(config)) {
    validateRnicRxPipelineConfig(config_);
    nic_rate_.rate = config_.pps_per_nic;
    if (config_.service.mode == RnicRxServiceMode::SerializedPacketBeats) {
        next_tick_ps_ = config_.service.phase_ps;
        service_cap_ = config_.service.token_capacity_bytes * kByteCreditDenominator;
        service_refill_ = config_.drain_bps * config_.service.period_ps;
    }
    if (config_.notification.enabled) {
        notification_ = std::make_unique<RnicCcNotificationPoint>(
            config_.notification);
    }
}

void RnicRxPipeline::drainTo(Picoseconds now_ps) {
    if (now_ps < last_now_ps_) {
        throw std::logic_error("RNIC receive pipeline time regressed");
    }
    if (config_.service.mode == RnicRxServiceMode::SerializedPacketBeats) {
        drainSerializedTo(now_ps);
        last_now_ps_ = now_ps;
        return;
    }
    const Picoseconds elapsed = now_ps - last_now_ps_;
    last_now_ps_ = now_ps;
    if (config_.drain_bps == 0 || occupancy_bytes_ == 0) {
        // With nothing queued the remainder must not carry credit forward: an
        // idle meter does not bank drain capacity it never used.
        drain_remainder_ = 0;
        return;
    }
    if (elapsed > std::numeric_limits<std::uint64_t>::max()
            / config_.drain_bps) {
        occupancy_bytes_ = 0;
        drain_remainder_ = 0;
        return;
    }
    const std::uint64_t bits_numerator =
        elapsed * config_.drain_bps + drain_remainder_;
    const std::uint64_t drained_bits = bits_numerator / kPicosecondsPerSecond;
    drain_remainder_ = bits_numerator % kPicosecondsPerSecond;
    const std::uint64_t drained_bytes = drained_bits / 8;
    // The bits that did not make a whole byte stay owed to the meter.
    drain_remainder_ += (drained_bits % 8) * kPicosecondsPerSecond;
    if (drained_bytes >= occupancy_bytes_) {
        occupancy_bytes_ = 0;
        drain_remainder_ = 0;
    } else {
        occupancy_bytes_ -= drained_bytes;
    }
}

void RnicRxPipeline::clockAfter(Picoseconds now_ps) noexcept {
    const auto phase = config_.service.phase_ps;
    const auto period = config_.service.period_ps;
    if (now_ps < phase) {
        next_tick_ps_ = phase;
        return;
    }
    const auto distance = period - (now_ps - phase) % period;
    if (distance > std::numeric_limits<Picoseconds>::max() - now_ps) {
        next_tick_ps_.reset();
    } else {
        next_tick_ps_ = now_ps + distance;
    }
}

void RnicRxPipeline::accrueServiceCredit(std::uint64_t ticks) {
    const auto room = service_cap_ - service_credit_;
    // Compare before multiplying, including a leap over a long credit wait.
    if (ticks >= ceilDivide(room, service_refill_)) {
        service_credit_ = service_cap_;
    } else {
        service_credit_ += ticks * service_refill_;
    }
}

std::optional<Picoseconds> RnicRxPipeline::nextServiceTime() const {
    const std::optional<Picoseconds> ack_due =
        earliestPendingCoalescedAckPs(this);
    if (!hasPendingService()) {
        return ack_due;
    }
    if (!next_tick_ps_.has_value()) {
        throw std::overflow_error("RNIC receive service timestamp horizon exhausted");
    }
    const auto cost = std::min(config_.service.beat_bytes, service_records_.front())
                      * kByteCreditDenominator;
    const auto owed = cost > service_credit_ ? cost - service_credit_ : 0;
    const auto ticks = std::max<std::uint64_t>(1, ceilDivide(owed, service_refill_));
    if (ticks - 1 > (std::numeric_limits<Picoseconds>::max() - *next_tick_ps_)
                   / config_.service.period_ps) {
        throw std::overflow_error("RNIC receive service timestamp horizon exhausted");
    }
    const Picoseconds beat_due =
        *next_tick_ps_ + (ticks - 1) * config_.service.period_ps;
    return earlierTime(beat_due, ack_due);
}

bool RnicRxPipeline::hasPendingService() const noexcept {
    return config_.service.mode == RnicRxServiceMode::SerializedPacketBeats
           && !service_records_.empty();
}

void RnicRxPipeline::drainSerializedTo(Picoseconds now_ps) {
    if (same_time_credit_.has_value()
        && now_ps > same_time_credit_->timestamp_ps) {
        // Even an off-grid positive empty interval ends the earned epoch.
        same_time_credit_.reset();
    }
    while (hasPendingService() && next_tick_ps_.has_value()
           && *next_tick_ps_ <= now_ps) {
        const auto cost =
            std::min(config_.service.beat_bytes, service_records_.front())
            * kByteCreditDenominator;
        const auto owed = cost > service_credit_ ? cost - service_credit_ : 0;
        const auto needed_ticks =
            std::max<std::uint64_t>(1, ceilDivide(owed, service_refill_));
        if (needed_ticks - 1
            > (std::numeric_limits<Picoseconds>::max() - *next_tick_ps_)
                / config_.service.period_ps) {
            throw std::overflow_error(
                "RNIC receive service timestamp horizon exhausted");
        }
        const std::optional<Picoseconds> next =
            *next_tick_ps_ + (needed_ticks - 1) * config_.service.period_ps;
        if (!next.has_value() || *next > now_ps) {
            // Finite backlog and a tiny rate must not loop once per idle clock.
            const auto ticks = (now_ps - *next_tick_ps_) / config_.service.period_ps + 1;
            accrueServiceCredit(ticks);
            clockAfter(now_ps);
            return;
        }
        const auto ticks = (*next - *next_tick_ps_) / config_.service.period_ps + 1;
        accrueServiceCredit(ticks);
        const auto bytes = std::min(config_.service.beat_bytes, service_records_.front());
        service_credit_ -= bytes * kByteCreditDenominator;
        occupancy_bytes_ -= bytes;
        // A legal debit remains observable even if the next clock overflows.
        counters_.ingress_occupancy_bytes = occupancy_bytes_;
        service_bytes_ += bytes;
        service_records_.front() -= bytes;
        if (service_records_.front() == 0) {
            service_records_.pop_front();
        }
        if (!hasPendingService() && *next == now_ps && service_credit_ != 0) {
            same_time_credit_ = SameTimeCredit{now_ps, service_credit_};
        }
        clockAfter(*next);
    }
    if (hasPendingService() && !next_tick_ps_.has_value()) {
        throw std::overflow_error("RNIC receive service timestamp horizon exhausted");
    }
    if (!hasPendingService()) {
        // The private exact-time candidate is not live credit or pending work.
        service_credit_ = 0;
        clockAfter(now_ps);
    }
}

void RnicRxPipeline::progress(Picoseconds now_ps) {
    drainTo(now_ps);
    counters_.ingress_occupancy_bytes = occupancy_bytes_;
    std::size_t flushed = 0;
    {
        std::lock_guard<std::mutex> lock(rxExtMutex());
        auto& map = rxExtMap();
        const auto it = map.find(this);
        if (it != map.end()) {
            flushed = flushExpiredCoalescedAcksLocked(
                it->second, now_ps, occupancy_bytes_);
        }
    }
    if (flushed != 0) {
        counters_.acks += flushed;
        nic_counters_.tx_packets_phy += flushed;
        nic_counters_.tx_bytes_phy += flushed * kAckWireBytes;
    }
}

RnicRxPipeline::QpState& RnicRxPipeline::qpState(const RnicRxPacket& packet) {
    const auto key = std::make_pair(packet.source, packet.qpn);
    const auto found = qps_.find(key);
    if (found != qps_.end()) {
        return found->second;
    }
    QpState state;
    state.service = packet.service;
    state.expected_psn = packet.psn;
    state.rate.rate = packet.service == RnicTransportService::Unreliable
        ? config_.ud_pps_per_qp
        : config_.rc_pps_per_qp;
    return qps_.emplace(key, state).first->second;
}

void RnicRxPipeline::notePause() {
    ++discards_since_pause_;
    if (discards_since_pause_ < config_.pause_discard_interval) {
        return;
    }
    discards_since_pause_ = 0;
    // A receiver under overload emits a global pause frame. The campaign
    // measured that no peer ever received one, so it is counted here and
    // never handed to a port.
    ++nic_counters_.tx_pause_ctrl_phy;
    ++nic_counters_.tx_global_pause;
}

void RnicRxPipeline::observeCongestion(
    const RnicRxPacket& packet,
    std::uint64_t observed_occupancy_bytes,
    Picoseconds now_ps,
    RnicRxResult& result) {
    if (notification_ == nullptr) {
        return;
    }
    const bool raised = notification_->observe(
        packet.source, packet.qpn, observed_occupancy_bytes, now_ps);
    const RnicCcNotificationCounters& counters = notification_->counters();
    counters_.cnps_sent = counters.sent;
    counters_.cnps_suppressed = counters.suppressed;
    counters_.congestion_observations = counters.observed;
    if (!raised) {
        return;
    }
    // The notification leaves as a wire packet, so it costs the receiver a
    // transmit exactly as an acknowledgement does. It is deliberately not
    // recorded on the marking counter: that one stays inert on silicon while
    // notifications are generated, and reproducing the pair is the point.
    ++nic_counters_.np_cnp_sent;
    ++nic_counters_.tx_packets_phy;
    nic_counters_.tx_bytes_phy += kCnpWireBytes;
    result.has_cnp = true;
    result.cnp_source = packet.source;
    result.cnp_qpn = packet.qpn;
}

RnicRxResult RnicRxPipeline::onPacket(
    const RnicRxPacket& packet,
    Picoseconds now_ps) {
    drainTo(now_ps);
    if (packet.wire_bytes == 0 || packet.payload_bytes > packet.wire_bytes) {
        throw std::invalid_argument("RNIC receive packet has no wire envelope");
    }

    RnicRxRefinementConfig refine_cfg;
    std::uint8_t roce_opcode =
        packet.service == RnicTransportService::Unreliable
        ? kRocev2OpcodeUdSend
        : kRocev2OpcodeSend;
    std::uint32_t packet_index = 0;
    std::size_t pre_flushed = 0;
    {
        std::lock_guard<std::mutex> lock(rxExtMutex());
        auto& map = rxExtMap();
        const auto it = map.find(this);
        if (it != map.end()) {
            refine_cfg = it->second.config;
            if (it->second.call_ctx.active) {
                roce_opcode = it->second.call_ctx.roce_opcode;
                packet_index = it->second.call_ctx.packet_index;
            }
            pre_flushed = flushExpiredCoalescedAcksLocked(
                it->second, now_ps, occupancy_bytes_);
        }
    }
    if (pre_flushed != 0) {
        counters_.acks += pre_flushed;
        nic_counters_.tx_packets_phy += pre_flushed;
        nic_counters_.tx_bytes_phy += pre_flushed * kAckWireBytes;
    }

    if (config_.service.mode == RnicRxServiceMode::SerializedPacketBeats) {
        const auto maximum = std::numeric_limits<std::uint64_t>::max();
        if (!next_tick_ps_.has_value()
            || packet.wire_bytes > maximum - occupancy_bytes_
            || packet.wire_bytes > maximum - counters_.wire_bytes_offered) {
            throw std::overflow_error("RNIC serialized receive packet arithmetic overflow");
        }
    }
    ++counters_.packets_offered;
    counters_.wire_bytes_offered += packet.wire_bytes;
    ++nic_counters_.rx_packets_phy;
    nic_counters_.rx_bytes_phy += packet.wire_bytes;

    RnicRxResult result;
    result.ingress_occupancy_bytes = occupancy_bytes_;

    // The notification point runs before the meter's verdict and on the
    // occupancy the packet would leave behind, so an arrival into a buffer
    // that is already too full to keep it is the loudest congestion signal
    // rather than a silent one. Nothing here changes what the meter then does.
    observeCongestion(
        packet, occupancy_bytes_ + packet.wire_bytes, now_ps, result);

    // Block one: the ingress meter. An overflow is a PHY discard with no
    // transport signal at all, which is what makes the loss silent.
    const bool bounded = config_.ingress_bytes != 0;
    if (bounded && occupancy_bytes_ + packet.wire_bytes > config_.ingress_bytes) {
        ++counters_.packets_discarded_meter;
        ++nic_counters_.rx_discards_phy;
        ++nic_counters_.rx_prio0_discards;
        notePause();
        result.outcome = RnicRxOutcome::DiscardedSilently;
        result.ingress_occupancy_bytes = occupancy_bytes_;
        return result;
    }

    QpState& qp = qpState(packet);
    // Block two, first half: the packet-rate ceilings. A ceiling that is not
    // free discards at the PHY exactly as an overflow does, because the
    // packet never reaches the transport.
    if (!qp.rate.admits(now_ps) || !nic_rate_.admits(now_ps)) {
        ++counters_.packets_discarded_rate;
        ++nic_counters_.rx_discards_phy;
        ++nic_counters_.rx_prio0_discards;
        notePause();
        result.outcome = RnicRxOutcome::DiscardedSilently;
        result.ingress_occupancy_bytes = occupancy_bytes_;
        return result;
    }
    qp.rate.charge(now_ps, 1);
    nic_rate_.charge(now_ps, 1);

    if (config_.service.mode == RnicRxServiceMode::SerializedPacketBeats) {
        service_records_.push_back(packet.wire_bytes);
        // Every admission gate and the potentially throwing FIFO push has
        // succeeded. A transport sequence rejection still consumes ingress.
        if (same_time_credit_.has_value()
            && same_time_credit_->timestamp_ps == now_ps) {
            service_credit_ = same_time_credit_->numerator;
            same_time_credit_.reset();
        }
    }
    occupancy_bytes_ += packet.wire_bytes;
    if (occupancy_bytes_ > counters_.ingress_high_watermark_bytes) {
        counters_.ingress_high_watermark_bytes = occupancy_bytes_;
    }
    counters_.ingress_occupancy_bytes = occupancy_bytes_;
    result.ingress_occupancy_bytes = occupancy_bytes_;
    ++counters_.packets_admitted;
    counters_.wire_bytes_admitted += packet.wire_bytes;

    // Block two, second half: the responder's sequence check. Unreliable
    // datagrams have none, which is precisely why their loss is invisible.
    if (packet.service == RnicTransportService::Unreliable) {
        ++counters_.packets_delivered;
        counters_.payload_bytes_delivered += packet.payload_bytes;
        if (packet.last_of_message
            && ((refine_cfg.flags & kRnicRxRefineWriteOnlyCounter) == 0
                || isWriteCompletionOpcode(roce_opcode))) {
            ++nic_counters_.rx_write_requests;
        }
        result.outcome = RnicRxOutcome::Delivered;
        return result;
    }

    if (refine_cfg.flags == 0) {
        if (packet.psn == qp.expected_psn) {
            ++qp.expected_psn;
            qp.in_recovery = false;
            ++counters_.packets_delivered;
            counters_.payload_bytes_delivered += packet.payload_bytes;
            if (packet.last_of_message) {
                ++nic_counters_.rx_write_requests;
            }
            ++counters_.acks;
            ++nic_counters_.tx_packets_phy;
            nic_counters_.tx_bytes_phy += kAckWireBytes;
            result.outcome = RnicRxOutcome::Delivered;
            result.has_reply = true;
            result.reply_kind = NetworkPacketKind::Ack;
            result.reply_psn = packet.psn;
            result.reply_wire_bytes = kAckWireBytes;
            return result;
        }

        if (packet.psn < qp.expected_psn) {
            ++counters_.packets_discarded_duplicate;
            ++nic_counters_.duplicate_request;
            ++counters_.acks;
            ++nic_counters_.tx_packets_phy;
            nic_counters_.tx_bytes_phy += kAckWireBytes;
            result.outcome = RnicRxOutcome::DiscardedDuplicate;
            result.has_reply = true;
            result.reply_kind = NetworkPacketKind::Ack;
            result.reply_psn = qp.expected_psn == 0 ? 0 : qp.expected_psn - 1;
            result.reply_wire_bytes = kAckWireBytes;
            return result;
        }

        ++counters_.packets_discarded_sequence;
        result.outcome = RnicRxOutcome::DiscardedOutOfSequence;
        if (!qp.in_recovery
            || packet.kind == NetworkPacketKind::Retransmission) {
            qp.in_recovery = true;
            ++nic_counters_.out_of_sequence;
            ++counters_.naks;
            ++nic_counters_.tx_packets_phy;
            nic_counters_.tx_bytes_phy += kAckWireBytes;
            result.has_reply = true;
            result.reply_kind = NetworkPacketKind::Nak;
            result.reply_psn = qp.expected_psn;
            result.reply_wire_bytes = kAckWireBytes;
        }
        return result;
    }

    const auto qp_key = std::make_pair(packet.source, packet.qpn);
    const bool use_write_only =
        (refine_cfg.flags & kRnicRxRefineWriteOnlyCounter) != 0;
    const bool use_ack_msn = (refine_cfg.flags & kRnicRxRefineAckMsn) != 0;
    const bool use_coalesce =
        (refine_cfg.flags & kRnicRxRefineAckCoalescing) != 0;
    const bool use_rq_rnr = (refine_cfg.flags & kRnicRxRefineRqRnr) != 0;

    if (packet.psn == qp.expected_psn) {
        bool rnr_rejected = false;
        bool emit_immediate_ack = true;
        bool flushed_prior_pending = false;
        std::uint32_t reply_psn = packet.psn;
        std::uint32_t reply_msn = 0;

        {
            std::lock_guard<std::mutex> lock(rxExtMutex());
            RxPipelineExtensionState& ext = rxExtMap()[this];
            RxQpExtState& qpe = ext.qps[qp_key];

            const bool needs_rq_now = use_rq_rnr
                && ((roce_opcode == kRocev2OpcodeSend
                     || roce_opcode == kRocev2OpcodeSendWithImm)
                        ? !qpe.rq_bound_in_flight
                        : (roce_opcode == kRocev2OpcodeRdmaWriteWithImm
                           && packet.last_of_message));
            if (needs_rq_now) {
                std::uint64_t& avail = ext.rq_credits[packet.qpn];
                if (avail == 0) {
                    rnr_rejected = true;
                    qpe.rnr_waiting = true;
                    if (qpe.has_pending_ack) {
                        RnicRxExtendedVerdict pending_reply;
                        pending_reply.base.outcome = RnicRxOutcome::Delivered;
                        pending_reply.base.has_reply = true;
                        pending_reply.base.reply_kind = NetworkPacketKind::Ack;
                        pending_reply.base.reply_psn = qpe.pending_ack_psn;
                        pending_reply.base.reply_wire_bytes = kAckWireBytes;
                        pending_reply.base.ingress_occupancy_bytes =
                            occupancy_bytes_;
                        pending_reply.reply_msn =
                            use_ack_msn ? qpe.pending_ack_msn : 0u;
                        pending_reply.reply_departed_at_ps = now_ps;
                        ext.deferred_replies.push_back(pending_reply);
                        qpe.has_pending_ack = false;
                        qpe.pending_ack_run = 0;
                        flushed_prior_pending = true;
                    }
                    reply_psn = qp.expected_psn;
                    reply_msn = use_ack_msn ? qpe.msn : 0u;
                } else {
                    --avail;
                    if (!packet.last_of_message) {
                        qpe.rq_bound_in_flight = true;
                    }
                }
            }

            if (!rnr_rejected) {
                qpe.rnr_waiting = false;
                if (packet.last_of_message) {
                    qpe.rq_bound_in_flight = false;
                    qpe.msn = (qpe.msn + 1u) & kAethMsnMask;
                }
                reply_msn = use_ack_msn ? qpe.msn : 0u;
                if (use_coalesce) {
                    if (!qpe.has_pending_ack) {
                        qpe.has_pending_ack = true;
                        qpe.pending_ack_psn = packet.psn;
                        qpe.pending_ack_msn = qpe.msn;
                        qpe.pending_ack_run = 1u;
                        if (refine_cfg.ack_hold_ps
                            > std::numeric_limits<Picoseconds>::max()
                                - now_ps) {
                            throw std::overflow_error(
                                "RNIC ACK coalescing hold timestamp overflow");
                        }
                        qpe.pending_ack_depart_ps =
                            now_ps + refine_cfg.ack_hold_ps;
                    } else {
                        qpe.pending_ack_psn = packet.psn;
                        qpe.pending_ack_msn = qpe.msn;
                        ++qpe.pending_ack_run;
                    }
                    if (qpe.pending_ack_run
                            >= refine_cfg.ack_coalesce_max_packets
                        || refine_cfg.ack_hold_ps == 0) {
                        reply_psn = qpe.pending_ack_psn;
                        reply_msn = use_ack_msn ? qpe.pending_ack_msn : 0u;
                        qpe.has_pending_ack = false;
                        qpe.pending_ack_run = 0;
                        emit_immediate_ack = true;
                    } else {
                        emit_immediate_ack = false;
                    }
                }
            }

            if (ext.call_ctx.active) {
                ext.call_ctx.verdict.rnr_rejected = rnr_rejected;
                ext.call_ctx.verdict.reply_msn =
                    (rnr_rejected || emit_immediate_ack) ? reply_msn : 0u;
                ext.call_ctx.verdict.reply_departed_at_ps =
                    (rnr_rejected || emit_immediate_ack) ? now_ps : 0;
            }
        }

        if (flushed_prior_pending) {
            ++counters_.acks;
            ++nic_counters_.tx_packets_phy;
            nic_counters_.tx_bytes_phy += kAckWireBytes;
        }

        if (rnr_rejected) {
            ++counters_.packets_discarded_sequence;
            ++counters_.naks;
            ++nic_counters_.tx_packets_phy;
            nic_counters_.tx_bytes_phy += kAckWireBytes;
            result.outcome = RnicRxOutcome::DiscardedOutOfSequence;
            result.has_reply = true;
            result.reply_kind = NetworkPacketKind::Nak;
            result.reply_psn = reply_psn;
            result.reply_wire_bytes = kAckWireBytes;
            return result;
        }

        ++qp.expected_psn;
        qp.in_recovery = false;
        ++counters_.packets_delivered;
        counters_.payload_bytes_delivered += packet.payload_bytes;
        if (packet.last_of_message
            && (!use_write_only || isWriteCompletionOpcode(roce_opcode))) {
            ++nic_counters_.rx_write_requests;
        }
        result.outcome = RnicRxOutcome::Delivered;
        if (emit_immediate_ack) {
            ++counters_.acks;
            ++nic_counters_.tx_packets_phy;
            nic_counters_.tx_bytes_phy += kAckWireBytes;
            result.has_reply = true;
            result.reply_kind = NetworkPacketKind::Ack;
            result.reply_psn = reply_psn;
            result.reply_wire_bytes = kAckWireBytes;
        }
        return result;
    }

    if (packet.psn < qp.expected_psn) {
        std::uint32_t reply_msn = 0;
        {
            std::lock_guard<std::mutex> lock(rxExtMutex());
            RxPipelineExtensionState& ext = rxExtMap()[this];
            RxQpExtState& qpe = ext.qps[qp_key];
            qpe.has_pending_ack = false;
            qpe.pending_ack_run = 0;
            reply_msn = use_ack_msn ? qpe.msn : 0u;
            if (ext.call_ctx.active) {
                ext.call_ctx.verdict.reply_msn = reply_msn;
                ext.call_ctx.verdict.reply_departed_at_ps = now_ps;
            }
        }
        ++counters_.packets_discarded_duplicate;
        ++nic_counters_.duplicate_request;
        ++counters_.acks;
        ++nic_counters_.tx_packets_phy;
        nic_counters_.tx_bytes_phy += kAckWireBytes;
        result.outcome = RnicRxOutcome::DiscardedDuplicate;
        result.has_reply = true;
        result.reply_kind = NetworkPacketKind::Ack;
        result.reply_psn = qp.expected_psn == 0 ? 0 : qp.expected_psn - 1;
        result.reply_wire_bytes = kAckWireBytes;
        return result;
    }

    bool suppress_for_rnr_tail = false;
    bool flushed_prior_pending = false;
    std::uint32_t reply_msn = 0;
    {
        std::lock_guard<std::mutex> lock(rxExtMutex());
        RxPipelineExtensionState& ext = rxExtMap()[this];
        RxQpExtState& qpe = ext.qps[qp_key];
        if (qpe.rnr_waiting && packet_index > 0) {
            suppress_for_rnr_tail = true;
        } else if (qpe.has_pending_ack) {
            RnicRxExtendedVerdict pending_reply;
            pending_reply.base.outcome = RnicRxOutcome::Delivered;
            pending_reply.base.has_reply = true;
            pending_reply.base.reply_kind = NetworkPacketKind::Ack;
            pending_reply.base.reply_psn = qpe.pending_ack_psn;
            pending_reply.base.reply_wire_bytes = kAckWireBytes;
            pending_reply.base.ingress_occupancy_bytes = occupancy_bytes_;
            pending_reply.reply_msn = use_ack_msn ? qpe.pending_ack_msn : 0u;
            pending_reply.reply_departed_at_ps = now_ps;
            ext.deferred_replies.push_back(pending_reply);
            qpe.has_pending_ack = false;
            qpe.pending_ack_run = 0;
            flushed_prior_pending = true;
        }
        reply_msn = use_ack_msn ? qpe.msn : 0u;
        if (ext.call_ctx.active && !suppress_for_rnr_tail
            && (!qp.in_recovery
                || packet.kind == NetworkPacketKind::Retransmission)) {
            ext.call_ctx.verdict.reply_msn = reply_msn;
            ext.call_ctx.verdict.reply_departed_at_ps = now_ps;
        }
    }
    if (flushed_prior_pending) {
        ++counters_.acks;
        ++nic_counters_.tx_packets_phy;
        nic_counters_.tx_bytes_phy += kAckWireBytes;
    }

    ++counters_.packets_discarded_sequence;
    result.outcome = RnicRxOutcome::DiscardedOutOfSequence;
    if (!suppress_for_rnr_tail
        && (!qp.in_recovery
            || packet.kind == NetworkPacketKind::Retransmission)) {
        qp.in_recovery = true;
        ++nic_counters_.out_of_sequence;
        ++counters_.naks;
        ++nic_counters_.tx_packets_phy;
        nic_counters_.tx_bytes_phy += kAckWireBytes;
        result.has_reply = true;
        result.reply_kind = NetworkPacketKind::Nak;
        result.reply_psn = qp.expected_psn;
        result.reply_wire_bytes = kAckWireBytes;
    }
    return result;
}

const RnicRxPipelineConfig& RnicRxPipeline::config() const noexcept {
    return config_;
}

const RnicRxPipelineCounters& RnicRxPipeline::counters() const noexcept {
    return counters_;
}

const RnicNicCounters& RnicRxPipeline::nicCounters() const noexcept {
    return nic_counters_;
}

std::uint64_t RnicRxPipeline::ingressOccupancyBytes() const noexcept {
    return occupancy_bytes_;
}

void RnicRxPipeline::validateInvariants() const {
    const std::uint64_t accounted = counters_.packets_delivered
        + counters_.packets_discarded_meter
        + counters_.packets_discarded_rate
        + counters_.packets_discarded_sequence
        + counters_.packets_discarded_duplicate;
    if (accounted != counters_.packets_offered) {
        throw std::logic_error(
            "RNIC receive pipeline lost track of an offered packet");
    }
    if (counters_.packets_admitted
        != counters_.packets_delivered
            + counters_.packets_discarded_sequence
            + counters_.packets_discarded_duplicate) {
        throw std::logic_error(
            "RNIC ingress admissions disagree with the receive processor");
    }
    if (config_.ingress_bytes != 0
        && occupancy_bytes_ > config_.ingress_bytes) {
        throw std::logic_error("RNIC ingress buffer overfilled");
    }
    if (config_.service.mode == RnicRxServiceMode::SerializedPacketBeats) {
        if (same_time_credit_.has_value()) {
            const auto& candidate = *same_time_credit_;
            if (hasPendingService() || service_credit_ != 0
                || candidate.numerator == 0 || candidate.numerator > service_cap_
                || candidate.timestamp_ps != last_now_ps_
                || candidate.timestamp_ps < config_.service.phase_ps
                || (candidate.timestamp_ps - config_.service.phase_ps)
                    % config_.service.period_ps != 0) {
                throw std::logic_error("RNIC same-time receive credit isolation failed");
            }
        }
        std::uint64_t queued = 0;
        for (const auto remaining : service_records_) {
            if (remaining == 0 || remaining > occupancy_bytes_ - queued) {
                throw std::logic_error("RNIC serialized receive FIFO accounting failed");
            }
            queued += remaining;
        }
        if (queued != occupancy_bytes_ || service_credit_ > service_cap_
            || service_bytes_ != counters_.wire_bytes_admitted - occupancy_bytes_
            || (!hasPendingService() && service_credit_ != 0)) {
            throw std::logic_error("RNIC serialized receive conservation failed");
        }
    }
    if (nic_counters_.np_ecn_marked_roce_packets != 0
        || nic_counters_.rx_pause_ctrl_phy != 0
        || nic_counters_.rx_global_pause != 0
        || nic_counters_.rx_out_of_buffer != 0
        || nic_counters_.outbound_pci_stalled_rd != 0
        || nic_counters_.outbound_pci_stalled_wr != 0) {
        throw std::logic_error(
            "an RNIC counter the campaign measured inert has moved");
    }
}

}  // namespace simllm::rnic
