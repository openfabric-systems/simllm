#include "simllm/rnic/rnic_tx_pipeline.h"
#include "simllm/rnic/rnic_tx_extensions.h"

#include <algorithm>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "simllm/rnic/rnic_hw_profile.h"

namespace simllm::rnic {
namespace {

constexpr std::uint64_t kPicosecondsPerSecond = 1000000000000ULL;

struct TxPipelineExtensionState {
    bool exact_wire_headers{false};
    bool pending_idle_gate_reset{false};
    std::map<WqeId, std::pair<std::uint8_t, std::uint32_t>> wqe_meta;
    RnicCcReactionPoint* reaction_ptr{nullptr};
    bool loss_burst_mode{false};
    std::uint32_t burst_quiet_packets{kDefaultLossBurstQuietPackets};
    std::uint32_t burst_max_span_packets{kDefaultLossBurstMaxSpanPackets};
    bool has_issued_psn{false};
    std::uint32_t highest_issued_psn{0};
    bool loss_burst_active{false};
    std::uint32_t loss_burst_start_psn{0};
    std::uint32_t loss_burst_high_water_psn{0};
    std::uint32_t clean_delivered_after_high_water{0};
};

std::mutex& txExtMutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<const RnicTxPipeline*, TxPipelineExtensionState>& txExtMap() {
    static std::map<const RnicTxPipeline*, TxPipelineExtensionState> state;
    return state;
}

Picoseconds checkedAdd(Picoseconds lhs, Picoseconds rhs) {
    if (lhs > std::numeric_limits<Picoseconds>::max() - rhs) {
        throw std::overflow_error("RNIC transmit pipeline timestamp overflow");
    }
    return lhs + rhs;
}

bool shouldCountLossBurstSeqErr(
    const RnicTxPipeline* pipeline,
    std::uint32_t recovery_psn) noexcept {
    std::lock_guard<std::mutex> lock(txExtMutex());
    auto& map = txExtMap();
    const auto it = map.find(pipeline);
    if (it == map.end() || !it->second.loss_burst_mode) {
        return true;
    }
    TxPipelineExtensionState& ext = it->second;
    const std::uint32_t high_water = ext.has_issued_psn
        ? std::max(ext.highest_issued_psn, recovery_psn)
        : recovery_psn;
    if (!ext.loss_burst_active) {
        ext.loss_burst_active = true;
        ext.loss_burst_start_psn = recovery_psn;
        ext.loss_burst_high_water_psn = high_water;
        ext.clean_delivered_after_high_water = 0;
        return true;
    }
    if (recovery_psn >= ext.loss_burst_start_psn
        && (recovery_psn - ext.loss_burst_start_psn)
            >= ext.burst_max_span_packets) {
        ext.loss_burst_start_psn = recovery_psn;
        ext.loss_burst_high_water_psn = high_water;
        ext.clean_delivered_after_high_water = 0;
        return true;
    }
    ext.loss_burst_high_water_psn =
        std::max(ext.loss_burst_high_water_psn, high_water);
    ext.clean_delivered_after_high_water = 0;
    return false;
}

}  // namespace

void validateRnicTxPipelineConfig(const RnicTxPipelineConfig& config) {
    if (config.version != kRnicTxPipelineConfigVersion) {
        throw std::invalid_argument(
            "unsupported RNIC transmit pipeline config version");
    }
    if (!config.enabled) {
        throw std::invalid_argument(
            "RNIC transmit pipeline config is not enabled");
    }
    if (config.mtu_bytes == 0 || config.wire_header_bytes == 0) {
        throw std::invalid_argument(
            "RNIC transmit pipeline needs a positive MTU and wire header");
    }
    if (config.mtu_bytes
        > std::numeric_limits<std::uint64_t>::max() / 8
            - config.wire_header_bytes) {
        throw std::out_of_range("RNIC transmit pipeline MTU overflows");
    }
    if (!config.transport_enabled
        && (config.rto_ps != 0 || config.counts_local_ack_timeout)) {
        throw std::invalid_argument(
            "RNIC requester transport fields need the transport enabled");
    }
    if (config.reaction.enabled) {
        validateRnicCcReactionConfig(config.reaction);
    }
}

void validateRnicNicPacerConfig(const RnicNicPacerConfig& config) {
    if (config.version != kRnicNicPacerConfigVersion) {
        throw std::invalid_argument(
            "unsupported RNIC per-NIC pacer config version");
    }
}

Picoseconds RnicNicPacer::RateGate::delayFor(std::uint64_t units) {
    if (rate == 0 || units == 0) {
        return 0;
    }
    if (units > std::numeric_limits<std::uint64_t>::max()
            / kPicosecondsPerSecond) {
        throw std::overflow_error("RNIC per-NIC rate gate unit overflow");
    }
    const std::uint64_t scaled = units * kPicosecondsPerSecond;
    if (scaled > std::numeric_limits<std::uint64_t>::max() - remainder) {
        throw std::overflow_error("RNIC per-NIC rate gate remainder overflow");
    }
    const std::uint64_t numerator = scaled + remainder;
    remainder = numerator % rate;
    return numerator / rate;
}

RnicNicPacer::RnicNicPacer(RnicNicPacerConfig config)
    : config_(std::move(config)) {
    validateRnicNicPacerConfig(config_);
    nic_bits_.rate = config_.wire_bps_per_nic;
    nic_messages_.rate = config_.message_rate_per_nic;
}

void RnicNicPacer::attach(const RnicTxPipeline* qp) {
    if (qp == nullptr) {
        throw std::invalid_argument("RNIC per-NIC pacer rejects a null QP");
    }
    if (qp->config().wire_bps_per_nic != config_.wire_bps_per_nic
        || qp->config().message_rate_per_nic != config_.message_rate_per_nic) {
        throw std::invalid_argument(
            "RNIC per-NIC pacer ceilings must match attached QP NIC ceilings");
    }
    if (std::find(qps_.begin(), qps_.end(), qp) != qps_.end()) {
        throw std::invalid_argument(
            "RNIC per-NIC pacer rejects duplicate QP attachment");
    }
    qps_.push_back(qp);
    counters_.attached_qps = qps_.size();
}

void RnicNicPacer::detach(const RnicTxPipeline* qp) noexcept {
    const auto found = std::find(qps_.begin(), qps_.end(), qp);
    if (found == qps_.end()) {
        return;
    }
    const std::size_t index =
        static_cast<std::size_t>(std::distance(qps_.begin(), found));
    qps_.erase(found);
    if (qps_.empty()) {
        rr_cursor_ = 0;
    } else if (index < rr_cursor_) {
        --rr_cursor_;
    } else if (rr_cursor_ >= qps_.size()) {
        rr_cursor_ = 0;
    }
    counters_.attached_qps = qps_.size();
}

Picoseconds RnicNicPacer::nicFloorPs(bool is_first_packet) const noexcept {
    Picoseconds floor_ps = nic_bits_.free_at_ps;
    if (is_first_packet) {
        floor_ps = std::max(floor_ps, nic_messages_.free_at_ps);
    }
    return floor_ps;
}

bool RnicNicPacer::arbitrate(
    const RnicTxPipeline* caller,
    Picoseconds* out_caller_eligible_ps,
    bool* out_is_winner) const {
    if (caller == nullptr || out_caller_eligible_ps == nullptr
        || out_is_winner == nullptr || qps_.empty()) {
        return false;
    }
    Picoseconds caller_local = 0;
    bool caller_first = false;
    if (!caller->peekReadyCandidate(&caller_local, &caller_first)) {
        return false;
    }
    *out_caller_eligible_ps = std::max(caller_local, nicFloorPs(caller_first));

    std::optional<Picoseconds> min_ps;
    std::vector<std::optional<Picoseconds>> candidates(qps_.size());
    for (std::size_t idx = 0; idx < qps_.size(); ++idx) {
        Picoseconds local = 0;
        bool is_first = false;
        if (!qps_[idx]->peekReadyCandidate(&local, &is_first)) {
            continue;
        }
        const Picoseconds cand = std::max(local, nicFloorPs(is_first));
        candidates[idx] = cand;
        if (!min_ps.has_value() || cand < *min_ps) {
            min_ps = cand;
        }
    }
    if (!min_ps.has_value()) {
        *out_is_winner = false;
        return false;
    }
    const RnicTxPipeline* winner = nullptr;
    for (std::size_t offset = 0; offset < qps_.size(); ++offset) {
        const std::size_t idx = (rr_cursor_ + offset) % qps_.size();
        if (candidates[idx].has_value() && *candidates[idx] == *min_ps) {
            winner = qps_[idx];
            break;
        }
    }
    *out_is_winner = (winner == caller);
    return true;
}

void RnicNicPacer::chargeGrant(
    const RnicTxPipeline* winner,
    Picoseconds now_ps,
    std::uint64_t wire_bytes,
    bool is_first_packet) {
    const auto found = std::find(qps_.begin(), qps_.end(), winner);
    if (found == qps_.end()) {
        throw std::logic_error(
            "RNIC per-NIC pacer charged by an unattached QP");
    }
    nic_bits_.free_at_ps =
        checkedAdd(now_ps, nic_bits_.delayFor(wire_bytes * 8));
    if (is_first_packet) {
        nic_messages_.free_at_ps =
            checkedAdd(now_ps, nic_messages_.delayFor(1));
        ++counters_.messages_arbitrated;
    }
    ++counters_.packets_arbitrated;
    counters_.wire_bytes_arbitrated += wire_bytes;
    const std::size_t index =
        static_cast<std::size_t>(std::distance(qps_.begin(), found));
    rr_cursor_ = (index + 1) % qps_.size();
}

void RnicNicPacer::noteArbiterStall() noexcept {
    ++counters_.arbiter_stalls;
}

const RnicNicPacerConfig& RnicNicPacer::config() const noexcept {
    return config_;
}

const RnicNicPacerCounters& RnicNicPacer::counters() const noexcept {
    return counters_;
}

Picoseconds RnicTxPipeline::RateGate::delayFor(std::uint64_t units) {
    if (rate == 0 || units == 0) {
        return 0;
    }
    if (units > std::numeric_limits<std::uint64_t>::max()
            / kPicosecondsPerSecond) {
        throw std::overflow_error("RNIC rate gate unit overflow");
    }
    const std::uint64_t scaled = units * kPicosecondsPerSecond;
    if (scaled > std::numeric_limits<std::uint64_t>::max() - remainder) {
        throw std::overflow_error("RNIC rate gate remainder overflow");
    }
    const std::uint64_t numerator = scaled + remainder;
    remainder = numerator % rate;
    return numerator / rate;
}

RnicTxPipeline::RnicTxPipeline(
    RnicTxPipelineConfig config,
    NetworkPort& downstream,
    RnicNicPacer* shared_nic_pacer)
    : config_(std::move(config)),
      downstream_(downstream),
      shared_nic_pacer_(shared_nic_pacer) {
    validateRnicTxPipelineConfig(config_);
    const NetworkPortCapabilities downstream_caps = downstream_.capabilities();
    if (downstream_caps.abi_version != kNetworkPortAbiVersionV2
        || !downstream_caps.packet_attempt_events) {
        throw std::invalid_argument(
            "RNIC transmit pipeline requires an ABI v2 packet-attempt port");
    }
    next_psn_ = config_.initial_psn;
    qp_bits_.rate = config_.wire_bps_per_qp;
    nic_bits_.rate = config_.wire_bps_per_nic;
    qp_messages_.rate = config_.message_rate_per_qp;
    nic_messages_.rate = config_.message_rate_per_nic;
    if (config_.reaction.enabled) {
        reaction_ = std::make_unique<RnicCcReactionPoint>(config_.reaction);
        cc_bits_.rate = reaction_->rateBps();
        refreshReactionCounters();
        std::lock_guard<std::mutex> lock(txExtMutex());
        txExtMap()[this].reaction_ptr = reaction_.get();
    }
    if (shared_nic_pacer_ != nullptr) {
        shared_nic_pacer_->attach(this);
    }
}

RnicTxPipeline::~RnicTxPipeline() {
    if (shared_nic_pacer_ != nullptr) {
        shared_nic_pacer_->detach(this);
    }
    if (reaction_ != nullptr) {
        clearRnicCcReactionExtensions(*reaction_);
    }
    std::lock_guard<std::mutex> lock(txExtMutex());
    txExtMap().erase(this);
}

void setRnicTxPipelineExactWireHeaders(
    RnicTxPipeline& pipeline,
    bool enabled) {
    std::lock_guard<std::mutex> lock(txExtMutex());
    txExtMap()[&pipeline].exact_wire_headers = enabled;
}

bool rnicTxPipelineExactWireHeaders(
    const RnicTxPipeline& pipeline) noexcept {
    std::lock_guard<std::mutex> lock(txExtMutex());
    const auto& map = txExtMap();
    const auto it = map.find(&pipeline);
    return it != map.end() ? it->second.exact_wire_headers : false;
}

void registerRnicTxPipelineWqeMetadata(
    RnicTxPipeline& pipeline,
    WqeId wqe_id,
    std::uint8_t roce_opcode,
    std::uint32_t sge_count) {
    std::lock_guard<std::mutex> lock(txExtMutex());
    txExtMap()[&pipeline].wqe_meta[wqe_id] =
        std::make_pair(roce_opcode, sge_count);
}

void setRnicTxPipelineInflightLimits(
    RnicTxPipeline& pipeline,
    std::uint64_t max_inflight_wqes,
    std::uint64_t max_inflight_bytes,
    std::uint64_t max_inflight_packets) {
    if (pipeline.hasPendingWork()
        || pipeline.counters().inflight_wqes != 0
        || pipeline.counters().inflight_bytes != 0
        || pipeline.counters().inflight_packets != 0) {
        throw std::logic_error(
            "cannot reconfigure RNIC in-flight limits while work is active");
    }
    RnicTxPipelineConfig& mutable_cfg =
        const_cast<RnicTxPipelineConfig&>(pipeline.config());
    mutable_cfg.max_inflight_wqes = max_inflight_wqes;
    mutable_cfg.max_inflight_bytes = max_inflight_bytes;
    mutable_cfg.max_inflight_packets = max_inflight_packets;
    std::lock_guard<std::mutex> lock(txExtMutex());
    txExtMap()[&pipeline].pending_idle_gate_reset = true;
}

void setRnicTxPipelineLossBurstMode(
    RnicTxPipeline& pipeline,
    bool enabled,
    std::uint32_t quiet_packets,
    std::uint32_t max_span_packets) {
    if (enabled && (quiet_packets == 0 || max_span_packets == 0)) {
        throw std::invalid_argument(
            "RNIC loss-burst mode requires positive quiet and span bounds");
    }
    std::lock_guard<std::mutex> lock(txExtMutex());
    TxPipelineExtensionState& ext = txExtMap()[&pipeline];
    ext.loss_burst_mode = enabled;
    ext.burst_quiet_packets = quiet_packets;
    ext.burst_max_span_packets = max_span_packets;
    ext.loss_burst_active = false;
    ext.clean_delivered_after_high_water = 0;
}

bool rnicTxPipelineLossBurstMode(
    const RnicTxPipeline& pipeline) noexcept {
    std::lock_guard<std::mutex> lock(txExtMutex());
    const auto& map = txExtMap();
    const auto it = map.find(&pipeline);
    return it != map.end() ? it->second.loss_burst_mode : false;
}

void setRnicTxPipelineStagedDcqcn(
    RnicTxPipeline& pipeline,
    const RnicCcStagedConfig& staged_config) {
    RnicCcReactionPoint* reaction_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lock(txExtMutex());
        const auto& map = txExtMap();
        const auto it = map.find(&pipeline);
        if (it != map.end()) {
            reaction_ptr = it->second.reaction_ptr;
        }
    }
    if (reaction_ptr == nullptr || !pipeline.hasReactionPoint()) {
        throw std::logic_error(
            "RNIC transmit pipeline has no congestion reaction point");
    }
    setRnicCcReactionStagedConfig(*reaction_ptr, staged_config);
}

RnicCcExtendedState rnicTxPipelineCcExtendedState(
    const RnicTxPipeline& pipeline) noexcept {
    RnicCcReactionPoint* reaction_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lock(txExtMutex());
        const auto& map = txExtMap();
        const auto it = map.find(&pipeline);
        if (it != map.end()) {
            reaction_ptr = it->second.reaction_ptr;
        }
    }
    if (reaction_ptr == nullptr || !pipeline.hasReactionPoint()) {
        return RnicCcExtendedState{};
    }
    return rnicCcReactionExtendedState(*reaction_ptr);
}

void RnicTxPipeline::refreshReactionCounters() {
    if (reaction_ == nullptr) {
        return;
    }
    const RnicCcReactionCounters& source = reaction_->counters();
    counters_.cnps_handled = source.cnps_handled;
    counters_.cnps_ignored = source.cnps_ignored;
    counters_.rate_cuts = source.rate_cuts;
    counters_.rate_increases = source.rate_increases;
    counters_.min_rate_bps = source.min_rate_bps;
    counters_.current_rate_bps = reaction_->rateBps();
    counters_.alpha_ppm = reaction_->alphaPpm();
}

void RnicTxPipeline::onCongestionNotification(Picoseconds now_ps) {
    if (reaction_ == nullptr) {
        throw std::logic_error(
            "RNIC transmit pipeline has no congestion reaction point");
    }
    if (now_ps < last_now_ps_) {
        throw std::logic_error("RNIC congestion notification time regressed");
    }
    last_now_ps_ = now_ps;
    reaction_->onNotification(now_ps);
    // The notification counters live on the NIC-named facade too, because a
    // detection tool reads them there and not from the pipeline's own set.
    ++nic_counters_.rp_cnp_handled;
    refreshReactionCounters();
}

void RnicTxPipeline::onRateUpdate(
    std::uint64_t rate_bps,
    Picoseconds now_ps) {
    if (reaction_ == nullptr) {
        throw std::logic_error(
            "RNIC transmit pipeline has no congestion reaction point");
    }
    if (now_ps < last_now_ps_) {
        throw std::logic_error("RNIC rate update time regressed");
    }
    reaction_->onRateUpdate(rate_bps, now_ps);
    last_now_ps_ = now_ps;
    refreshReactionCounters();
}

void RnicTxPipeline::onPfcPaused(
    Picoseconds duration_ps,
    Picoseconds now_ps) {
    if (!config_.pfc_enabled) {
        throw std::logic_error(
            "RNIC transmit pipeline has no PFC pause control");
    }
    if (now_ps < last_now_ps_) {
        throw std::logic_error("RNIC PFC pause time regressed");
    }
    last_now_ps_ = now_ps;
    ++nic_counters_.rx_pause_ctrl_phy;
    if (duration_ps == 0) {
        pfc_indefinite_ = true;
    } else {
        pfc_indefinite_ = false;
        pfc_paused_until_ps_ = checkedAdd(now_ps, duration_ps);
    }
}

void RnicTxPipeline::onPfcResumed(Picoseconds now_ps) {
    if (!config_.pfc_enabled) {
        throw std::logic_error(
            "RNIC transmit pipeline has no PFC pause control");
    }
    if (now_ps < last_now_ps_) {
        throw std::logic_error("RNIC PFC resume time regressed");
    }
    last_now_ps_ = now_ps;
    const bool was_paused = pfc_indefinite_ || pfc_paused_until_ps_ > now_ps;
    pfc_indefinite_ = false;
    if (was_paused) {
        pfc_paused_until_ps_ = now_ps;
    }
}

bool RnicTxPipeline::hasReactionPoint() const noexcept {
    return reaction_ != nullptr;
}

bool RnicTxPipeline::hasPfcControl() const noexcept {
    return config_.pfc_enabled;
}

std::uint64_t RnicTxPipeline::reactionRateBps() const noexcept {
    return reaction_ == nullptr ? 0 : reaction_->rateBps();
}

void RnicTxPipeline::setUpstreamPeek(UpstreamPeekFn fn) {
    upstream_peek_ = std::move(fn);
}

bool RnicTxPipeline::peekReadyCandidate(
    Picoseconds* out_local_eligible_ps,
    bool* out_is_first_packet) const {
    if (out_local_eligible_ps == nullptr || out_is_first_packet == nullptr
        || pfc_indefinite_) {
        return false;
    }
    if (!queue_.empty()) {
        const QueueEntry& head = queue_.begin()->second;
        if (!windowAllows(head)) {
            return false;
        }
        *out_local_eligible_ps = localEligibleAt(head);
        const Extent& extent = extents_.at(head.extent_token);
        *out_is_first_packet =
            (extent.packets[head.packet_index].packet_index == 0);
        return true;
    }
    if (!upstream_peek_) {
        return false;
    }
    Picoseconds admitted_at_ps = 0;
    std::uint64_t payload_bytes = 0;
    if (!upstream_peek_(&admitted_at_ps, &payload_bytes)) {
        return false;
    }
    if (config_.max_inflight_wqes != 0
        && counters_.inflight_wqes >= config_.max_inflight_wqes) {
        return false;
    }
    const std::uint64_t first_pkt_bytes =
        std::min(config_.mtu_bytes, payload_bytes);
    if (config_.max_inflight_bytes != 0 && counters_.inflight_bytes != 0
        && counters_.inflight_bytes + first_pkt_bytes
            > config_.max_inflight_bytes) {
        return false;
    }
    if (config_.max_inflight_packets != 0 && counters_.inflight_packets != 0
        && counters_.inflight_packets >= config_.max_inflight_packets) {
        return false;
    }
    Picoseconds eligible = admitted_at_ps;
    eligible = std::max(eligible, window_open_ps_);
    eligible = std::max(eligible, pfc_paused_until_ps_);
    eligible = std::max(eligible, qp_bits_.free_at_ps);
    eligible = std::max(eligible, cc_bits_.free_at_ps);
    eligible = std::max(eligible, qp_messages_.free_at_ps);
    if (downstream_retry_at_ps_.has_value()) {
        eligible = std::max(eligible, *downstream_retry_at_ps_);
    }
    *out_local_eligible_ps = eligible;
    *out_is_first_packet = true;
    return true;
}

NetworkPortCapabilities RnicTxPipeline::capabilities() const noexcept {
    NetworkPortCapabilities caps;
    caps.abi_version = kNetworkPortAbiVersionV2;
    caps.packet_attempt_events = true;
    return caps;
}

NetworkSubmitResult RnicTxPipeline::trySubmit(
    const NetworkTxDescriptor& descriptor,
    Picoseconds now_ps) {
    if (descriptor.abi_version != kNetworkPortAbiVersionV2
        || descriptor.extent_count != 1 || descriptor.extent_index != 0) {
        return NetworkSubmitResult::rejected(
            DropLocation::TxPort, DropReason::PolicyRejected);
    }
    if (now_ps < last_now_ps_) {
        return NetworkSubmitResult::rejected(
            DropLocation::TxPort, DropReason::PolicyRejected);
    }
    last_now_ps_ = now_ps;

    const std::uint64_t mtu = config_.mtu_bytes;
    const std::uint64_t payload = descriptor.payload_bytes;
    std::uint8_t roce_opcode = descriptor.roce_opcode;
    std::uint32_t sge_count = descriptor.sge_count;
    bool exact_headers = false;
    bool reset_gate_remainders = false;
    {
        std::lock_guard<std::mutex> lock(txExtMutex());
        auto& map = txExtMap();
        const auto ext_it = map.find(this);
        if (ext_it != map.end()) {
            exact_headers = ext_it->second.exact_wire_headers;
            if (ext_it->second.pending_idle_gate_reset) {
                reset_gate_remainders = true;
                ext_it->second.pending_idle_gate_reset = false;
            }
            const auto meta_it = ext_it->second.wqe_meta.find(descriptor.wqe_id);
            if (meta_it != ext_it->second.wqe_meta.end()) {
                roce_opcode = meta_it->second.first;
                sge_count = meta_it->second.second;
                ext_it->second.wqe_meta.erase(meta_it);
            }
        }
    }
    if (reset_gate_remainders && queue_.empty()
        && counters_.inflight_packets == 0) {
        qp_bits_.remainder = 0;
        nic_bits_.remainder = 0;
        qp_messages_.remainder = 0;
        nic_messages_.remainder = 0;
        cc_bits_.remainder = 0;
    }
    if (roce_opcode > kRocev2OpcodeUdSendWithImm) {
        return NetworkSubmitResult::rejected(
            DropLocation::TxPort, DropReason::PolicyRejected);
    }
    if ((roce_opcode == kRocev2OpcodeUdSend
         || roce_opcode == kRocev2OpcodeUdSendWithImm)
        && payload > mtu) {
        return NetworkSubmitResult::rejected(
            DropLocation::TxPort, DropReason::PolicyRejected);
    }
    const std::uint64_t seg_bytes =
        (exact_headers
         && triggersAnom02TwoSgeSendSplit(roce_opcode, sge_count, payload, mtu))
        ? 512ULL
        : mtu;
    const std::uint64_t packet_count =
        payload == 0 ? 1 : (payload + seg_bytes - 1) / seg_bytes;
    if (packet_count > std::numeric_limits<std::uint32_t>::max()) {
        return NetworkSubmitResult::rejected(
            DropLocation::TxPort, DropReason::PolicyRejected);
    }

    NetworkTxDescriptor annotated_desc = descriptor;
    annotated_desc.roce_opcode = roce_opcode;
    annotated_desc.sge_count = sge_count;

    Extent extent;
    extent.extent_token = next_token_++;
    extent.wqe_id = descriptor.wqe_id;
    extent.descriptor = annotated_desc;
    extent.packets.reserve(static_cast<std::size_t>(packet_count));
    std::uint64_t offset = 0;
    for (std::uint64_t index = 0; index < packet_count; ++index) {
        Packet packet;
        packet.attempt_token = next_token_++;
        packet.packet_index = index;
        packet.payload_offset_bytes = offset;
        packet.payload_bytes = std::min(seg_bytes, payload - offset);
        const std::uint64_t hdr_bytes = exact_headers
            ? computeRocev2PacketHeaderBytes(
                  roce_opcode, index, packet_count)
            : config_.wire_header_bytes;
        packet.wire_bytes = packet.payload_bytes + hdr_bytes;
        packet.psn = next_psn_++;
        offset += packet.payload_bytes;
        extent.packets.push_back(packet);
    }
    if (offset != payload) {
        throw std::logic_error("RNIC packetizer lost payload bytes");
    }

    const NetworkToken token = extent.extent_token;
    const auto inserted = extents_.emplace(token, std::move(extent));
    if (!inserted.second) {
        throw std::logic_error("duplicate RNIC transmit extent token");
    }
    for (std::size_t index = 0;
         index < inserted.first->second.packets.size();
         ++index) {
        queue_.emplace(
            inserted.first->second.packets[index].psn,
            QueueEntry{token, index, now_ps});
    }
    ++counters_.extents_accepted;
    return NetworkSubmitResult::accepted(token);
}

Picoseconds RnicTxPipeline::localEligibleAt(const QueueEntry& entry) const {
    const Extent& extent = extents_.at(entry.extent_token);
    const Packet& packet = extent.packets[entry.packet_index];
    Picoseconds eligible = entry.queued_at_ps;
    eligible = std::max(eligible, window_open_ps_);
    eligible = std::max(eligible, pfc_paused_until_ps_);
    eligible = std::max(eligible, qp_bits_.free_at_ps);
    eligible = std::max(eligible, cc_bits_.free_at_ps);
    if (packet.packet_index == 0) {
        eligible = std::max(eligible, qp_messages_.free_at_ps);
    }
    if (downstream_retry_at_ps_.has_value()) {
        eligible = std::max(eligible, *downstream_retry_at_ps_);
    }
    return eligible;
}

Picoseconds RnicTxPipeline::eligibleAt(const QueueEntry& entry) const {
    const Extent& extent = extents_.at(entry.extent_token);
    const Packet& packet = extent.packets[entry.packet_index];
    Picoseconds eligible = localEligibleAt(entry);
    if (shared_nic_pacer_ != nullptr) {
        eligible = std::max(
            eligible,
            shared_nic_pacer_->nicFloorPs(packet.packet_index == 0));
    } else {
        eligible = std::max(eligible, nic_bits_.free_at_ps);
        if (packet.packet_index == 0) {
            eligible = std::max(eligible, nic_messages_.free_at_ps);
        }
    }
    return eligible;
}

bool RnicTxPipeline::windowAllows(const QueueEntry& entry) const {
    const Extent& extent = extents_.at(entry.extent_token);
    const Packet& packet = extent.packets[entry.packet_index];
    if (!extent.in_flight && config_.max_inflight_wqes != 0
        && counters_.inflight_wqes >= config_.max_inflight_wqes) {
        return false;
    }
    // A bound smaller than one packet would deadlock the queue, so an empty
    // window always admits its head.
    if (config_.max_inflight_bytes != 0 && counters_.inflight_bytes != 0
        && counters_.inflight_bytes + packet.payload_bytes
            > config_.max_inflight_bytes) {
        return false;
    }
    if (config_.max_inflight_packets != 0 && counters_.inflight_packets != 0
        && counters_.inflight_packets >= config_.max_inflight_packets) {
        return false;
    }
    return true;
}

std::vector<NetworkEvent> RnicTxPipeline::goBackN(
    std::uint32_t psn,
    Picoseconds now_ps) {
    std::vector<NetworkEvent> events;
    for (auto live = live_psns_.lower_bound(psn); live != live_psns_.end();) {
        Extent& extent = extents_.at(live->second.first);
        Packet& packet = extent.packets[live->second.second];

        // Close the attempt the responder threw away, so the work queue sees
        // one clean lifecycle per attempt instead of a token that vanishes.
        NetworkEvent dropped = packet.started;
        dropped.kind = NetworkEventKind::Dropped;
        dropped.event_time_ps = now_ps;
        dropped.drop_location = DropLocation::RxPort;
        dropped.drop_reason = DropReason::QueueOverflow;
        dropped.drop_evidence = DropEvidenceProvenance::Inferred;
        dropped.drop_resource_id = packet.attempt_token;
        events.push_back(dropped);

        // Its terminal is still coming. Dropping the binding makes the
        // arriving terminal stale, which is what it is: the attempt it names
        // has already been replaced.
        if (packet.downstream_token != 0) {
            downstream_tokens_.erase(packet.downstream_token);
            packet.downstream_token = 0;
        }

        counters_.inflight_packets -= 1;
        counters_.inflight_bytes -= packet.payload_bytes;
        ++counters_.packets_dropped;
        packet.issued = false;
        packet.attempt_token = next_token_++;
        ++packet.transmission_attempt;
        ++counters_.packets_retransmitted;
        ++nic_counters_.roce_adp_retrans;
        ++nic_counters_.roce_slow_restart_cnps;
        queue_.emplace(
            packet.psn,
            QueueEntry{extent.extent_token, live->second.second, now_ps});
        live = live_psns_.erase(live);
    }
    return events;
}

std::optional<Picoseconds> RnicTxPipeline::earliestTimeout() const {
    if (!config_.transport_enabled || config_.rto_ps == 0
        || live_psns_.empty()) {
        return std::nullopt;
    }
    // Sequence numbers are issued in order and a recovery replays them in
    // order, so the lowest live sequence number is always the oldest attempt
    // and its deadline is the earliest. That keeps this O(1) on a path the
    // event loop walks once per step.
    const auto& oldest = *live_psns_.begin();
    const Extent& extent = extents_.at(oldest.second.first);
    const Packet& packet = extent.packets[oldest.second.second];
    return checkedAdd(packet.issued_at_ps, config_.rto_ps);
}

std::vector<NetworkEvent> RnicTxPipeline::onTransportPacket(
    const RnicTransportPacket& packet,
    Picoseconds now_ps) {
    if (!config_.transport_enabled) {
        throw std::logic_error(
            "RNIC transmit pipeline has no requester transport");
    }
    if (now_ps < last_now_ps_) {
        throw std::logic_error("RNIC requester transport time regressed");
    }
    last_now_ps_ = now_ps;
    if (packet.kind != NetworkPacketKind::Nak) {
        // An ACK arrives as the downstream port's delivery terminal, so a
        // duplicate one here carries no new information.
        return {};
    }
    ++counters_.naks_received;
    if (in_recovery_ && packet.psn >= recovery_psn_) {
        // The responder emits one NAK per epoch; a second inside the same
        // episode would replay the replay.
        return {};
    }
    in_recovery_ = true;
    recovery_psn_ = packet.psn;
    ++counters_.recovery_episodes;
    if (shouldCountLossBurstSeqErr(this, packet.psn)) {
        ++nic_counters_.packet_seq_err;
    }
    return goBackN(packet.psn, now_ps);
}

std::vector<NetworkEvent> RnicTxPipeline::releaseDue(Picoseconds now_ps) {
    if (now_ps < last_now_ps_) {
        throw std::logic_error("RNIC transmit pipeline time regressed");
    }
    last_now_ps_ = now_ps;
    if (reaction_ != nullptr) {
        // Alpha decay and the additive increase are timers, so they run
        // whether or not there is anything to send. A caller that steps
        // without traffic still gets an honest rate out of the next release.
        reaction_->progress(now_ps);
        refreshReactionCounters();
    }
    std::vector<NetworkEvent> events;
    if (config_.transport_enabled && config_.rto_ps != 0) {
        // A packet the responder never saw draws no NAK, so the only way out
        // is the timer. One expiry recovers the whole window from it.
        for (;;) {
            const auto deadline = earliestTimeout();
            if (!deadline.has_value() || *deadline > now_ps) {
                break;
            }
            const std::uint32_t psn = live_psns_.begin()->first;
            ++counters_.timeouts;
            ++counters_.recovery_episodes;
            if (config_.counts_local_ack_timeout) {
                ++nic_counters_.local_ack_timeout_err;
            }
            in_recovery_ = true;
            recovery_psn_ = psn;
            const std::vector<NetworkEvent> closed = goBackN(psn, now_ps);
            events.insert(events.end(), closed.begin(), closed.end());
        }
    }
    while (!queue_.empty()) {
        if (pfc_indefinite_) {
            ++counters_.pacer_stalls;
            break;
        }
        const QueueEntry entry = queue_.begin()->second;
        if (!windowAllows(entry)) {
            ++counters_.window_stalls;
            break;
        }
        Picoseconds eligible = 0;
        if (shared_nic_pacer_ != nullptr) {
            bool is_winner = false;
            if (!shared_nic_pacer_->arbitrate(this, &eligible, &is_winner)) {
                ++counters_.pacer_stalls;
                break;
            }
            if (eligible > now_ps) {
                ++counters_.pacer_stalls;
                break;
            }
            if (!is_winner) {
                ++counters_.pacer_stalls;
                shared_nic_pacer_->noteArbiterStall();
                break;
            }
            if (eligible < now_ps) {
                ++counters_.late_releases;
            }
        } else {
            eligible = eligibleAt(entry);
            if (eligible > now_ps) {
                ++counters_.pacer_stalls;
                break;
            }
            if (eligible < now_ps) {
                ++counters_.late_releases;
            }
        }

        Extent& extent = extents_.at(entry.extent_token);
        Packet& packet = extent.packets[entry.packet_index];

        NetworkTxDescriptor descriptor = extent.descriptor;
        descriptor.abi_version = kNetworkPortAbiVersionV2;
        descriptor.payload_bytes = packet.payload_bytes;
        descriptor.payload_offset_bytes = packet.payload_offset_bytes;
        descriptor.wire_bytes = packet.wire_bytes;
        descriptor.extent_index =
            static_cast<std::uint32_t>(packet.packet_index);
        descriptor.extent_count =
            static_cast<std::uint32_t>(extent.packets.size());
        descriptor.eligible_at_ps = now_ps;
        descriptor.psn = packet.psn;
        descriptor.transmission_attempt = packet.transmission_attempt;
        const NetworkSubmitResult result =
            downstream_.trySubmit(descriptor, now_ps);
        if (result.status == NetworkSubmitStatus::Busy) {
            if (!result.has_retry_time || result.retry_at_ps <= now_ps) {
                throw std::logic_error(
                    "busy RNIC packet port must provide a future retry time");
            }
            downstream_retry_at_ps_ = result.retry_at_ps;
            ++counters_.downstream_busy;
            break;
        }
        downstream_retry_at_ps_.reset();

        NetworkEvent started;
        started.abi_version = kNetworkPortAbiVersionV2;
        started.scope = NetworkEventScope::PacketAttempt;
        started.kind = NetworkEventKind::PacketTxStarted;
        started.token = packet.attempt_token;
        started.parent_token = extent.extent_token;
        started.wqe_id = extent.wqe_id;
        started.event_time_ps = now_ps;
        started.extent_index = 0;
        started.packet_index = packet.packet_index;
        started.transmission_attempt = packet.transmission_attempt;
        started.payload_offset_bytes = packet.payload_offset_bytes;
        started.payload_bytes = packet.payload_bytes;
        started.wire_bytes = packet.wire_bytes;
        started.packet_kind = packet.transmission_attempt == 0
            ? NetworkPacketKind::Data
            : NetworkPacketKind::Retransmission;
        packet.started = started;
        packet.issued = true;
        packet.issued_at_ps = now_ps;

        if (result.status == NetworkSubmitStatus::Rejected) {
            // A refused packet is a controlled drop at the port. The queue
            // still needs the started event first, so the attempt has a
            // lifecycle rather than a terminal out of nowhere.
            ++counters_.downstream_rejected;
            events.push_back(started);
            NetworkEvent dropped = started;
            dropped.kind = NetworkEventKind::Dropped;
            dropped.drop_location = result.rejection_location;
            dropped.drop_reason = result.rejection_reason;
            dropped.drop_evidence = DropEvidenceProvenance::Controlled;
            dropped.drop_resource_id = packet.attempt_token;
            events.push_back(dropped);
            queue_.erase(queue_.begin());
            ++counters_.packets_issued;
            ++counters_.packets_dropped;
            if (!extent.in_flight) {
                extent.in_flight = true;
                ++counters_.inflight_wqes;
            }
            ++extent.issued_count;
            extent.dropped = true;
            extent.drop_location = dropped.drop_location;
            extent.drop_reason = dropped.drop_reason;
            extent.drop_evidence = dropped.drop_evidence;
            extent.drop_resource_id = dropped.drop_resource_id;
            retirePacket(extent, packet);
            if (extent.terminal_count == extent.packets.size()) {
                NetworkEvent terminal;
                terminal.abi_version = kNetworkPortAbiVersionV2;
                terminal.scope = NetworkEventScope::FlowExtent;
                terminal.kind = NetworkEventKind::Dropped;
                terminal.token = extent.extent_token;
                terminal.wqe_id = extent.wqe_id;
                terminal.event_time_ps = now_ps;
                terminal.drop_location = extent.drop_location;
                terminal.drop_reason = extent.drop_reason;
                terminal.drop_evidence = extent.drop_evidence;
                terminal.drop_resource_id = extent.drop_resource_id;
                events.push_back(terminal);
                counters_.inflight_wqes -= 1;
                window_open_ps_ = now_ps;
                ++counters_.extents_completed;
                extents_.erase(entry.extent_token);
            }
            continue;
        }

        if (result.token == 0) {
            throw std::logic_error(
                "RNIC packet port returned an invalid acceptance");
        }
        if (!downstream_tokens_
                 .emplace(
                     result.token,
                     DownstreamBinding{
                         entry.extent_token,
                         entry.packet_index,
                         packet.transmission_attempt})
                 .second) {
            throw std::logic_error("duplicate RNIC packet port token");
        }
        packet.downstream_token = result.token;
        if (config_.transport_enabled) {
            live_psns_[packet.psn] =
                std::make_pair(entry.extent_token, entry.packet_index);
            if (in_recovery_ && packet.psn == recovery_psn_) {
                // The replay this episode was opened for is on the wire, so
                // the episode is closed. A later NAK at the same number is
                // then a new loss, not an echo of this one, and absorbing it
                // would leave the connection waiting on the timer.
                in_recovery_ = false;
            }
            std::lock_guard<std::mutex> lock(txExtMutex());
            auto& map = txExtMap();
            const auto ext_it = map.find(this);
            if (ext_it != map.end()) {
                TxPipelineExtensionState& ext = ext_it->second;
                if (!ext.has_issued_psn
                    || packet.psn > ext.highest_issued_psn) {
                    ext.has_issued_psn = true;
                    ext.highest_issued_psn = packet.psn;
                }
            }
        }

        qp_bits_.free_at_ps = checkedAdd(
            now_ps, qp_bits_.delayFor(packet.wire_bytes * 8));
        if (reaction_ != nullptr) {
            // The gate charges at the rate the reaction point holds right now.
            // A rate that has changed abandons the old rate's fractional
            // remainder rather than carrying it across, because a remainder is
            // a numerator over a denominator that no longer applies.
            const std::uint64_t current = reaction_->rateBps();
            if (current != cc_bits_.rate) {
                cc_bits_.rate = current;
                cc_bits_.remainder = 0;
            }
            cc_bits_.free_at_ps = checkedAdd(
                now_ps, cc_bits_.delayFor(packet.wire_bytes * 8));
        }
        if (packet.packet_index == 0) {
            qp_messages_.free_at_ps =
                checkedAdd(now_ps, qp_messages_.delayFor(1));
        }
        if (shared_nic_pacer_ != nullptr) {
            shared_nic_pacer_->chargeGrant(
                this, now_ps, packet.wire_bytes, packet.packet_index == 0);
        } else {
            nic_bits_.free_at_ps = checkedAdd(
                now_ps, nic_bits_.delayFor(packet.wire_bytes * 8));
            if (packet.packet_index == 0) {
                nic_messages_.free_at_ps =
                    checkedAdd(now_ps, nic_messages_.delayFor(1));
            }
        }

        if (!extent.in_flight) {
            extent.in_flight = true;
            ++counters_.inflight_wqes;
        }
        ++counters_.inflight_packets;
        counters_.inflight_bytes += packet.payload_bytes;
        ++extent.issued_count;
        ++counters_.packets_issued;
        counters_.payload_bytes += packet.payload_bytes;
        counters_.wire_bytes += packet.wire_bytes;
        if (reaction_ != nullptr) {
            noteRnicCcReactionTxBytes(*reaction_, packet.wire_bytes, now_ps);
            refreshReactionCounters();
        }
        events.push_back(started);
        queue_.erase(queue_.begin());
    }
    return events;
}

void RnicTxPipeline::retirePacket(Extent& extent, Packet& packet) {
    if (packet.terminal) {
        throw std::logic_error("RNIC packet attempt retired twice");
    }
    packet.terminal = true;
    ++extent.terminal_count;
}

std::vector<NetworkEvent> RnicTxPipeline::onDownstreamEvent(
    const NetworkEvent& event) {
    if (event.event_time_ps < last_now_ps_) {
        throw std::logic_error("RNIC transmit pipeline event time regressed");
    }
    last_now_ps_ = event.event_time_ps;
    const auto mapping = downstream_tokens_.find(event.token);
    if (mapping == downstream_tokens_.end()) {
        if (config_.transport_enabled) {
            // A terminal for an attempt go-back-N already replaced. The work
            // queue closed that attempt when the recovery episode opened, so
            // there is nothing left to say about it.
            ++counters_.stale_terminals;
            return {};
        }
        throw std::logic_error("unknown RNIC packet port token");
    }
    Extent& extent = extents_.at(mapping->second.extent_token);
    Packet& packet = extent.packets[mapping->second.packet_index];

    std::vector<NetworkEvent> events;
    NetworkEvent upstream = packet.started;
    upstream.event_time_ps = event.event_time_ps;
    upstream.ecn_marked = event.ecn_marked;
    bool terminal = false;
    switch (event.kind) {
    case NetworkEventKind::PacketTxFinished:
        upstream.kind = NetworkEventKind::PacketTxFinished;
        break;
    case NetworkEventKind::PacketRxArrived:
        upstream.kind = NetworkEventKind::PacketRxArrived;
        break;
    case NetworkEventKind::Delivered:
        upstream.kind = NetworkEventKind::Delivered;
        terminal = true;
        ++counters_.packets_delivered;
        if (config_.transport_enabled) {
            live_psns_.erase(packet.psn);
            packet.downstream_token = 0;
            if (in_recovery_ && packet.psn >= recovery_psn_) {
                in_recovery_ = false;
            }
            std::lock_guard<std::mutex> lock(txExtMutex());
            auto& map = txExtMap();
            const auto ext_it = map.find(this);
            if (ext_it != map.end() && ext_it->second.loss_burst_active) {
                TxPipelineExtensionState& ext = ext_it->second;
                if (packet.psn > ext.loss_burst_high_water_psn) {
                    ++ext.clean_delivered_after_high_water;
                    if (ext.clean_delivered_after_high_water
                        >= ext.burst_quiet_packets) {
                        ext.loss_burst_active = false;
                        ext.clean_delivered_after_high_water = 0;
                    }
                }
            }
        }
        break;
    case NetworkEventKind::Dropped:
        if (config_.transport_enabled) {
            // A port that reports the loss itself carries the same
            // information a NAK would, so it opens the same episode. The
            // attempt's own drop terminal comes out of go-back-N, not from
            // here, so the lifecycle is closed exactly once.
            downstream_tokens_.erase(mapping);
            if (in_recovery_ && packet.psn >= recovery_psn_) {
                ++counters_.stale_terminals;
                return {};
            }
            in_recovery_ = true;
            recovery_psn_ = packet.psn;
            ++counters_.recovery_episodes;
            if (shouldCountLossBurstSeqErr(this, packet.psn)) {
                ++nic_counters_.packet_seq_err;
            }
            return goBackN(packet.psn, event.event_time_ps);
        }
        upstream.kind = NetworkEventKind::Dropped;
        upstream.drop_location = event.drop_location;
        upstream.drop_reason = event.drop_reason;
        upstream.drop_evidence = event.drop_evidence
                == DropEvidenceProvenance::None
            ? DropEvidenceProvenance::Observed
            : event.drop_evidence;
        upstream.drop_resource_id = event.drop_resource_id == 0
            ? packet.attempt_token
            : event.drop_resource_id;
        terminal = true;
        ++counters_.packets_dropped;
        extent.dropped = true;
        extent.drop_location = upstream.drop_location;
        extent.drop_reason = upstream.drop_reason;
        extent.drop_evidence = upstream.drop_evidence;
        extent.drop_resource_id = upstream.drop_resource_id;
        break;
    default:
        throw std::invalid_argument(
            "RNIC packet port emitted an unsupported event kind");
    }
    events.push_back(upstream);

    if (!terminal) {
        return events;
    }

    const bool was_window_blocked =
        !queue_.empty() && !windowAllows(queue_.begin()->second);
    downstream_tokens_.erase(mapping);
    retirePacket(extent, packet);
    counters_.inflight_packets -= 1;
    counters_.inflight_bytes -= packet.payload_bytes;
    if (was_window_blocked) {
        window_open_ps_ = event.event_time_ps;
    }
    if (extent.terminal_count != extent.packets.size()) {
        return events;
    }

    NetworkEvent extent_event;
    extent_event.abi_version = kNetworkPortAbiVersionV2;
    extent_event.scope = NetworkEventScope::FlowExtent;
    extent_event.token = extent.extent_token;
    extent_event.wqe_id = extent.wqe_id;
    extent_event.event_time_ps = event.event_time_ps;
    if (extent.dropped) {
        extent_event.kind = NetworkEventKind::Dropped;
        extent_event.drop_location = extent.drop_location;
        extent_event.drop_reason = extent.drop_reason;
        extent_event.drop_evidence = extent.drop_evidence;
        extent_event.drop_resource_id = extent.drop_resource_id;
    } else {
        extent_event.kind = NetworkEventKind::Delivered;
    }
    events.push_back(extent_event);
    counters_.inflight_wqes -= 1;
    ++counters_.extents_completed;
    window_open_ps_ = event.event_time_ps;
    extents_.erase(extent.extent_token);
    return events;
}

std::optional<Picoseconds> RnicTxPipeline::nextEventTime() const {
    const std::optional<Picoseconds> timeout = earliestTimeout();
    std::optional<Picoseconds> issue;
    if (!queue_.empty() && !pfc_indefinite_) {
        const QueueEntry& entry = queue_.begin()->second;
        if (windowAllows(entry)) {
            issue = std::max(eligibleAt(entry), last_now_ps_);
        }
    }
    // The reaction point's timers are only worth announcing while there is
    // something for a rate change to act on. An idle endpoint that advertised
    // an alpha tick every interval would never let a caller's loop terminate,
    // and its rate is caught up by the next release in any case.
    if (reaction_ != nullptr && hasPendingWork()) {
        const std::optional<Picoseconds> tick = reaction_->nextEventTime();
        if (tick.has_value()) {
            const Picoseconds due = std::max(*tick, last_now_ps_);
            issue = issue.has_value() ? std::min(*issue, due) : due;
        }
    }
    if (!timeout.has_value()) {
        return issue;
    }
    const Picoseconds due = std::max(*timeout, last_now_ps_);
    return issue.has_value() ? std::min(*issue, due) : due;
}

bool RnicTxPipeline::hasPendingWork() const noexcept {
    return !queue_.empty() || !extents_.empty();
}

const RnicTxPipelineConfig& RnicTxPipeline::config() const noexcept {
    return config_;
}

const RnicTxPipelineCounters& RnicTxPipeline::counters() const noexcept {
    return counters_;
}

const RnicNicCounters& RnicTxPipeline::nicCounters() const noexcept {
    return nic_counters_;
}

void RnicTxPipeline::validateInvariants() const {
    if (reaction_ != nullptr) {
        reaction_->validateInvariants();
    }
    std::uint64_t inflight_wqes = 0;
    std::uint64_t inflight_packets = 0;
    std::uint64_t inflight_bytes = 0;
    for (const auto& token_and_extent : extents_) {
        const Extent& extent = token_and_extent.second;
        if (extent.packets.empty()) {
            throw std::logic_error("RNIC transmit extent has no packets");
        }
        if (extent.terminal_count > extent.issued_count
            || extent.issued_count > extent.packets.size()) {
            throw std::logic_error("RNIC transmit extent counts are impossible");
        }
        if (extent.in_flight) {
            ++inflight_wqes;
        }
        std::uint64_t payload = 0;
        for (const Packet& packet : extent.packets) {
            payload += packet.payload_bytes;
            if (packet.terminal && !packet.issued) {
                throw std::logic_error(
                    "RNIC transmit packet retired before it was issued");
            }
            if (packet.issued && !packet.terminal) {
                ++inflight_packets;
                inflight_bytes += packet.payload_bytes;
            }
        }
        if (payload != extent.descriptor.payload_bytes) {
            throw std::logic_error(
                "RNIC packetizer does not conserve payload bytes");
        }
    }
    if (inflight_wqes != counters_.inflight_wqes
        || inflight_packets != counters_.inflight_packets
        || inflight_bytes != counters_.inflight_bytes) {
        throw std::logic_error(
            "RNIC transmit window counters disagree with its extents");
    }
    if (!config_.pfc_enabled && nic_counters_.rx_pause_ctrl_phy != 0) {
        throw std::logic_error(
            "RNIC transmit pipeline counted PFC pause while PFC is disabled");
    }
    if (counters_.packets_delivered + counters_.packets_dropped
        > counters_.packets_issued) {
        throw std::logic_error(
            "RNIC transmit pipeline retired more packets than it issued");
    }
}

}  // namespace simllm::rnic
