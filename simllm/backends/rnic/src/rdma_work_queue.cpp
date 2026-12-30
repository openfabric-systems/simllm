#include "simllm/rnic/rdma_work_queue.h"

#include <algorithm>
#include <cctype>
#include <deque>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace simllm::rnic {
namespace {

Picoseconds checkedAdd(Picoseconds lhs, Picoseconds rhs) {
    if (rhs > std::numeric_limits<Picoseconds>::max() - lhs) {
        throw std::overflow_error("RDMA work-queue timestamp overflow");
    }
    return lhs + rhs;
}

void validateServiceTime(Picoseconds value, const char* field_name) {
    constexpr Picoseconds max_service_time =
        static_cast<Picoseconds>(std::numeric_limits<std::int64_t>::max());
    if (value > max_service_time) {
        throw std::invalid_argument(
            std::string("RDMA work-queue ") + field_name
            + " must be between 0 and INT64_MAX ps");
    }
}

bool isNonblank(const std::string& text) {
    return !text.empty()
        && std::any_of(
            text.begin(),
            text.end(),
            [](unsigned char ch) { return std::isspace(ch) == 0; });
}

bool isSha256Hex(const std::string& value) {
    return value.size() == 64
        && std::all_of(
            value.begin(),
            value.end(),
            [](unsigned char ch) {
                return std::isdigit(ch) != 0 || (ch >= 'a' && ch <= 'f');
            });
}

using JsonFields = std::vector<std::pair<std::string, std::string>>;

std::string jsonString(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (const unsigned char ch : value) {
        switch (ch) {
        case '"':
            out << "\\\"";
            break;
        case '\\':
            out << "\\\\";
            break;
        case '\b':
            out << "\\b";
            break;
        case '\f':
            out << "\\f";
            break;
        case '\n':
            out << "\\n";
            break;
        case '\r':
            out << "\\r";
            break;
        case '\t':
            out << "\\t";
            break;
        default:
            if (ch < 0x20U) {
                out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                    << static_cast<unsigned int>(ch) << std::dec
                    << std::setfill(' ');
            } else {
                out << static_cast<char>(ch);
            }
        }
    }
    out << '"';
    return out.str();
}

std::string jsonObject(JsonFields fields) {
    std::sort(
        fields.begin(),
        fields.end(),
        [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
    std::ostringstream out;
    out << '{';
    for (std::size_t idx = 0; idx < fields.size(); ++idx) {
        if (idx > 0) {
            out << ',';
        }
        out << jsonString(fields[idx].first) << ':' << fields[idx].second;
    }
    out << '}';
    return out.str();
}

std::string jsonArray(const std::vector<std::string>& items) {
    std::ostringstream out;
    out << '[';
    for (std::size_t idx = 0; idx < items.size(); ++idx) {
        if (idx > 0) {
            out << ',';
        }
        out << items[idx];
    }
    out << ']';
    return out.str();
}

template <typename Integer>
std::string jsonInt(Integer value) {
    return std::to_string(value);
}

std::string jsonBool(bool value) {
    return value ? "true" : "false";
}

template <typename Integer>
std::string jsonOptInt(const std::optional<Integer>& value) {
    return value.has_value() ? jsonInt(*value) : "null";
}

std::string jsonOptString(const std::optional<std::string>& value) {
    return value.has_value() ? jsonString(*value) : "null";
}

std::string bookkeepingOpcodeName(RdmaWqeOpcode opcode) {
    switch (opcode) {
    case RdmaWqeOpcode::Send:
    case RdmaWqeOpcode::SendWithInv:
        return "send";
    case RdmaWqeOpcode::SendWithImm:
        return "send_with_imm";
    case RdmaWqeOpcode::RdmaWrite:
    case RdmaWqeOpcode::RdmaWriteWithImm:
        return "rdma_write";
    case RdmaWqeOpcode::RdmaRead:
        return "rdma_read";
    case RdmaWqeOpcode::AtomicCmpAndSwp:
        return "atomic_cmp_and_swp";
    case RdmaWqeOpcode::AtomicFetchAndAdd:
        return "atomic_fetch_and_add";
    case RdmaWqeOpcode::Recv:
        return "recv";
    default:
        throw std::invalid_argument("invalid RDMA WQE opcode");
    }
}

std::string bookkeepingStatusName(RdmaCompletionStatus status) {
    switch (status) {
    case RdmaCompletionStatus::Success:
        return "success";
    case RdmaCompletionStatus::TransportError:
    case RdmaCompletionStatus::LocalLengthError:
        return "transport_error";
    case RdmaCompletionStatus::NetworkRejected:
        return "network_rejected";
    case RdmaCompletionStatus::RnrRetryExceeded:
        return "rnr_retry_exceeded";
    case RdmaCompletionStatus::FlushError:
        return "flush_error";
    default:
        throw std::invalid_argument("invalid RDMA completion status");
    }
}

}  // namespace

const char* toString(RdmaWqKind kind) noexcept {
    switch (kind) {
    case RdmaWqKind::Send:
        return "send";
    case RdmaWqKind::Receive:
        return "receive";
    case RdmaWqKind::SharedReceive:
        return "shared_receive";
    default:
        return "invalid";
    }
}

const char* toString(RdmaWqeOpcode opcode) noexcept {
    switch (opcode) {
    case RdmaWqeOpcode::Send:
        return "send";
    case RdmaWqeOpcode::SendWithImm:
        return "send_with_imm";
    case RdmaWqeOpcode::SendWithInv:
        return "send_with_inv";
    case RdmaWqeOpcode::RdmaWrite:
        return "rdma_write";
    case RdmaWqeOpcode::RdmaWriteWithImm:
        return "rdma_write_with_imm";
    case RdmaWqeOpcode::RdmaRead:
        return "rdma_read";
    case RdmaWqeOpcode::AtomicCmpAndSwp:
        return "atomic_cmp_and_swp";
    case RdmaWqeOpcode::AtomicFetchAndAdd:
        return "atomic_fetch_and_add";
    case RdmaWqeOpcode::Recv:
        return "recv";
    default:
        return "invalid";
    }
}

const char* toString(RdmaWqeState state) noexcept {
    switch (state) {
    case RdmaWqeState::Posted:
        return "posted";
    case RdmaWqeState::Doorbelled:
        return "doorbelled";
    case RdmaWqeState::AwaitingFence:
        return "awaiting_fence";
    case RdmaWqeState::InFlight:
        return "in_flight";
    case RdmaWqeState::AwaitingOrderedRetirement:
        return "awaiting_ordered_retirement";
    case RdmaWqeState::RetiredUnsignaled:
        return "retired_unsignaled";
    case RdmaWqeState::CompletionPending:
        return "completion_pending";
    case RdmaWqeState::CqeVisible:
        return "cqe_visible";
    case RdmaWqeState::Reclaimed:
        return "reclaimed";
    case RdmaWqeState::Completed:
        return "completed";
    case RdmaWqeState::Error:
        return "error";
    default:
        return "invalid";
    }
}

const char* toString(RdmaCompletionStatus status) noexcept {
    switch (status) {
    case RdmaCompletionStatus::Success:
        return "success";
    case RdmaCompletionStatus::TransportError:
        return "transport_error";
    case RdmaCompletionStatus::NetworkRejected:
        return "network_rejected";
    case RdmaCompletionStatus::RnrRetryExceeded:
        return "rnr_retry_exceeded";
    case RdmaCompletionStatus::LocalLengthError:
        return "local_length_error";
    case RdmaCompletionStatus::FlushError:
        return "flush_error";
    default:
        return "invalid";
    }
}

const char* toString(RdmaPostStatus status) noexcept {
    switch (status) {
    case RdmaPostStatus::Accepted:
        return "accepted";
    case RdmaPostStatus::SqFull:
        return "sq_full";
    case RdmaPostStatus::RqFull:
        return "rq_full";
    case RdmaPostStatus::SrqFull:
        return "srq_full";
    case RdmaPostStatus::Fatal:
        return "fatal";
    default:
        return "invalid";
    }
}

const char* toString(RdmaSqReclaimReason reason) noexcept {
    switch (reason) {
    case RdmaSqReclaimReason::SignaledCqPoll:
        return "signaled_cq_poll";
    case RdmaSqReclaimReason::LaterSignaledCqPoll:
        return "later_signaled_cq_poll";
    case RdmaSqReclaimReason::ModeledDrain:
        return "modeled_drain";
    case RdmaSqReclaimReason::QpTeardown:
        return "qp_teardown";
    default:
        return "invalid";
    }
}

const char* toString(RdmaCqNotificationReason reason) noexcept {
    switch (reason) {
    case RdmaCqNotificationReason::ImmediateExistingCqe:
        return "immediate_existing_cqe";
    case RdmaCqNotificationReason::CountThreshold:
        return "count_threshold";
    case RdmaCqNotificationReason::PeriodTimer:
        return "period_timer";
    default:
        return "invalid";
    }
}

bool isOneSidedOpcode(RdmaWqeOpcode opcode) noexcept {
    switch (opcode) {
    case RdmaWqeOpcode::RdmaWrite:
    case RdmaWqeOpcode::RdmaRead:
    case RdmaWqeOpcode::AtomicCmpAndSwp:
    case RdmaWqeOpcode::AtomicFetchAndAdd:
        return true;
    default:
        return false;
    }
}

bool consumesResponderRecv(RdmaWqeOpcode opcode) noexcept {
    switch (opcode) {
    case RdmaWqeOpcode::Send:
    case RdmaWqeOpcode::SendWithImm:
    case RdmaWqeOpcode::SendWithInv:
    case RdmaWqeOpcode::RdmaWriteWithImm:
        return true;
    default:
        return false;
    }
}

std::uint64_t cqeStrideBytes(RdmaCqeFormatProfile profile) {
    switch (profile) {
    case RdmaCqeFormatProfile::Cqe64:
        return 64;
    case RdmaCqeFormatProfile::Cqe128:
        return 128;
    default:
        throw std::invalid_argument("unsupported RDMA CQE format profile");
    }
}

RdmaWqebbEncoding computeSendWqebbEncoding(
    const RdmaSendWr& wr,
    std::uint64_t max_inline_bytes) {
    RdmaWqebbEncoding enc;
    enc.control_bytes = 16;
    switch (wr.opcode) {
    case RdmaWqeOpcode::Send:
    case RdmaWqeOpcode::SendWithImm:
    case RdmaWqeOpcode::SendWithInv:
        enc.transport_bytes = 0;
        break;
    case RdmaWqeOpcode::RdmaWrite:
    case RdmaWqeOpcode::RdmaWriteWithImm:
    case RdmaWqeOpcode::RdmaRead:
        enc.transport_bytes = 16;
        break;
    case RdmaWqeOpcode::AtomicCmpAndSwp:
    case RdmaWqeOpcode::AtomicFetchAndAdd:
        if (wr.payload_bytes != 8 || wr.inline_data || wr.sge_count != 1) {
            throw std::invalid_argument(
                "RDMA atomic WR requires 8-byte single-SGE non-inline payload");
        }
        enc.transport_bytes = 32;
        break;
    case RdmaWqeOpcode::Recv:
    default:
        throw std::invalid_argument("invalid send WQE opcode");
    }

    if (wr.payload_bytes == 0) {
        if (wr.inline_data || wr.sge_count != 0) {
            throw std::invalid_argument(
                "zero-byte send WQE requires sge_count == 0 and inline_data == false");
        }
        enc.data_segment_bytes = 0;
        enc.uses_inline_payload = false;
    } else if (wr.inline_data) {
        if (wr.opcode == RdmaWqeOpcode::RdmaRead
            || wr.opcode == RdmaWqeOpcode::AtomicCmpAndSwp
            || wr.opcode == RdmaWqeOpcode::AtomicFetchAndAdd) {
            throw std::invalid_argument(
                "RDMA read and atomic opcodes do not allow inline send data");
        }
        if (wr.payload_bytes > max_inline_bytes) {
            throw std::invalid_argument(
                "RDMA inline payload exceeds SQ max_inline_bytes");
        }
        const std::uint64_t raw_inline = 4ULL + wr.payload_bytes;
        enc.data_segment_bytes = ((raw_inline + 15ULL) / 16ULL) * 16ULL;
        enc.uses_inline_payload = true;
    } else {
        if (wr.sge_count == 0 || wr.sge_count > 64) {
            throw std::invalid_argument(
                "non-inline RDMA send with positive payload requires 1..64 SGEs");
        }
        enc.data_segment_bytes = 16ULL * static_cast<std::uint64_t>(wr.sge_count);
        enc.uses_inline_payload = false;
    }

    enc.total_wqe_bytes =
        enc.control_bytes + enc.transport_bytes + enc.data_segment_bytes;
    enc.wqebb_count =
        (enc.total_wqe_bytes + kRdmaWqebbBytes - 1ULL) / kRdmaWqebbBytes;
    return enc;
}

bool RdmaWqeKey::operator==(const RdmaWqeKey& other) const noexcept {
    return endpoint == other.endpoint && wq_kind == other.wq_kind
        && wq_id == other.wq_id && post_sequence == other.post_sequence;
}

bool RdmaWqeKey::operator<(const RdmaWqeKey& other) const noexcept {
    return std::tie(endpoint, wq_kind, wq_id, post_sequence)
        < std::tie(
               other.endpoint,
               other.wq_kind,
               other.wq_id,
               other.post_sequence);
}

std::optional<Picoseconds> RdmaWqeTimeline::derivedStartLatencyPs() const {
    if (!first_packet_at_ps.has_value()) {
        return std::nullopt;
    }
    const Picoseconds base = ibverbs_entry_at_ps.value_or(posted_at_ps);
    if (*first_packet_at_ps < base) {
        throw std::logic_error(
            "RDMA WQE first_packet_at_ps predates entry/post timestamp");
    }
    return *first_packet_at_ps - base;
}

class RdmaWorkQueueSession::Impl {
public:
    using QueuePairId = std::pair<std::uint32_t, std::uint64_t>;
    using EndpointQpn = std::pair<std::uint32_t, std::uint32_t>;
    using PendingCqeKey = std::pair<Picoseconds, std::uint64_t>;

    struct CqObject {
        RdmaCqConfig config;
        std::uint64_t stride_bytes{64};
        std::size_t max_mini_per_title{7};
        Picoseconds write_cursor_ps{0};
        std::uint64_t next_cqe_sequence{1};
        std::uint64_t logical_visible{0};
        std::uint64_t logical_polled{0};
        std::uint64_t title_written{0};
        std::uint64_t mini_written{0};
        std::uint64_t physical_bytes_written{0};
        std::uint64_t overruns{0};
        std::size_t high_watermark{0};

        // Compression run tracker at scheduling/write time.
        bool compression_run_open{false};
        RdmaWqKind run_wq_kind{RdmaWqKind::Send};
        std::uint64_t run_wq_id{0};
        std::size_t run_mini_count{0};

        std::map<PendingCqeKey, RdmaNormalizedCqe> pending;
        std::deque<RdmaNormalizedCqe> visible;

        // Moderation and completion-channel arming state.
        RdmaCqArmState arm_state{RdmaCqArmState::Disarmed};
        Picoseconds armed_at_ps{0};
        std::uint64_t notified_through_cqe_seq{0};
        std::size_t qualifying_since_arm{0};
        std::optional<Picoseconds> moderation_deadline_ps;
        std::uint64_t notifications_emitted{0};
    };

    struct PendingNetworkOutcome {
        NetworkEvent event;
        RdmaCompletionStatus status{RdmaCompletionStatus::Success};
    };

    struct SqObject {
        RdmaSqConfig config;
        NetworkPortCapabilities port_caps;
        std::uint64_t next_post_sequence{1};
        std::uint64_t next_retire_sequence{1};
        std::uint64_t reclaimed_through_sequence{0};
        std::uint64_t wr_producer_cursor{0};
        std::uint64_t wqebb_producer_cursor{0};
        std::size_t occupied_wr_entries{0};
        std::size_t occupied_wqebbs{0};
        std::size_t wr_high_watermark{0};
        std::size_t wqebb_high_watermark{0};
        std::uint64_t posted_wqes{0};
        std::uint64_t doorbells{0};
        std::uint64_t doorbelled_wqes{0};
        std::uint64_t reclaimed_wqes{0};
        std::uint64_t sq_full_rejections{0};
        std::uint64_t next_batch_id{1};

        Picoseconds doorbell_cursor_ps{0};
        Picoseconds fetch_cursor_ps{0};
        Picoseconds scheduler_cursor_ps{0};
        Picoseconds retirement_cursor_ps{0};
        bool network_blocked{false};
        std::optional<Picoseconds> network_retry_at_ps;
        bool torn_down{false};

        std::vector<WqeId> sequence_to_wqe;
        std::deque<WqeId> unpublished;
        std::deque<WqeId> awaiting_fence;
        std::deque<WqeId> ready;
        std::map<NetworkToken, WqeId> inflight;
        std::set<NetworkToken> seen_tokens;
        std::map<NetworkToken, WqeId> live_packet_attempts;
        std::map<WqeId, PendingNetworkOutcome> pending_outcomes;
    };

    struct RqObject {
        RdmaRqConfig config;
        std::uint64_t next_post_sequence{1};
        std::uint64_t producer_cursor{0};
        std::size_t occupied_entries{0};
        std::size_t high_watermark{0};
        std::uint64_t posted_wqes{0};
        std::uint64_t matched_wqes{0};
        std::uint64_t reclaimed_wqes{0};
        std::uint64_t full_rejections{0};
        bool torn_down{false};
        std::deque<WqeId> available;
    };

    struct SrqObject {
        RdmaSrqConfig config;
        std::uint64_t next_post_sequence{1};
        std::uint64_t producer_cursor{0};
        std::size_t occupied_entries{0};
        std::size_t high_watermark{0};
        std::uint64_t posted_wqes{0};
        std::uint64_t matched_wqes{0};
        std::uint64_t reclaimed_wqes{0};
        std::uint64_t full_rejections{0};
        bool lwm_armed{false};
        bool torn_down{false};
        std::deque<WqeId> available;
    };

    struct ResponderTarget {
        RdmaWqKind kind{RdmaWqKind::Receive};
        std::uint64_t wq_id{0};
    };

    void validateCallerTime(Picoseconds now_ps) const {
        if (now_ps < last_time_ps_) {
            throw std::logic_error("RDMA work-queue session time regressed");
        }
    }

    void observeTime(Picoseconds now_ps) {
        validateCallerTime(now_ps);
        last_time_ps_ = now_ps;
    }

    static void validateTransportMetadata(
        const std::string& transport_kind,
        std::uint64_t transport_object_id) {
        if (!isNonblank(transport_kind)) {
            throw std::invalid_argument("transport_kind must be nonblank");
        }
        if ((transport_kind == "none") != (transport_object_id == 0)) {
            throw std::invalid_argument(
                "transport_kind and transport_object_id disagree on presence");
        }
    }

    void registerCq(const RdmaCqConfig& config) {
        if (config.cq_id == 0 || config.cq_depth == 0) {
            throw std::invalid_argument(
                "RDMA CQ requires positive cq_id and cq_depth");
        }
        const std::uint64_t stride = cqeStrideBytes(config.format_profile);
        if (config.compression_mode != RdmaCqeCompressionMode::Disabled
            && config.compression_mode
                != RdmaCqeCompressionMode::MiniCqeSameQueue) {
            throw std::invalid_argument("unsupported RDMA CQE compression mode");
        }
        if (config.moderation_max_count == 0) {
            throw std::invalid_argument(
                "RDMA CQ moderation_max_count must be positive");
        }
        validateServiceTime(
            config.moderation_period_ps, "moderation_period_ps");
        validateServiceTime(
            config.cqe_write_service_ps, "cqe_write_service_ps");
        if (config.pcie_binding.has_value()) {
            if (config.pcie_binding->fabric == nullptr
                || config.pcie_binding->cq_memory_path_id == 0
                || config.pcie_binding->completion_ordering_domain == 0
                || config.pcie_binding->client_id == 0
                || config.pcie_binding->first_byte_offset >= 4096
                || config.cqe_write_service_ps != 0) {
                throw std::invalid_argument(
                    "invalid RDMA CQ PCIe binding or mixed scalar CQE service");
            }
        }
        const QueuePairId id{config.endpoint, config.cq_id};
        if (cqs_.count(id) != 0) {
            throw std::invalid_argument(
                "duplicate standalone CQ identity in endpoint registry");
        }
        CqObject cq;
        cq.config = config;
        cq.stride_bytes = stride;
        cq.max_mini_per_title =
            static_cast<std::size_t>((stride / kRdmaMiniCqeBytes) - 1ULL);
        cqs_.emplace(id, std::move(cq));
    }

    void registerSq(const RdmaSqConfig& config) {
        if (config.sq_id == 0 || config.qpn == 0
            || config.policy_context_token == 0 || config.sq_wr_depth == 0
            || config.sq_wqebb_capacity == 0 || config.network_port == nullptr) {
            throw std::invalid_argument(
                "RDMA SQ requires positive IDs/depths and an attached NetworkPort");
        }
        validateServiceTime(config.doorbell_service_ps, "doorbell_service_ps");
        validateServiceTime(
            config.wqe_fetch_per_wqebb_ps, "wqe_fetch_per_wqebb_ps");
        validateServiceTime(
            config.qpc_lookup_service_ps, "qpc_lookup_service_ps");
        validateServiceTime(
            config.payload_dma_per_64b_ps, "payload_dma_per_64b_ps");
        validateServiceTime(
            config.scheduler_service_ps, "scheduler_service_ps");
        if (!config.qpc_lookup_enabled && config.qpc_lookup_service_ps != 0) {
            throw std::invalid_argument(
                "disabled QPC lookup cannot charge qpc_lookup_service_ps");
        }
        if (cqs_.count({config.endpoint, config.send_cq_id}) == 0) {
            throw std::invalid_argument(
                "RDMA SQ references an unknown or cross-endpoint send CQ");
        }
        const QueuePairId id{config.endpoint, config.sq_id};
        if (sqs_.count(id) != 0) {
            throw std::invalid_argument(
                "duplicate SQ identity in endpoint registry");
        }
        SqObject sq;
        sq.config = config;
        sq.port_caps = config.network_port->capabilities();
        if (sq.port_caps.abi_version != kNetworkPortAbiVersionV1
            && sq.port_caps.abi_version != kNetworkPortAbiVersionV2) {
            throw std::invalid_argument(
                "RDMA SQ NetworkPort advertises unsupported ABI");
        }
        sqs_.emplace(id, std::move(sq));
    }

    void registerRq(const RdmaRqConfig& config) {
        if (config.rq_id == 0 || config.qpn == 0 || config.rq_depth == 0
            || config.max_sges == 0) {
            throw std::invalid_argument(
                "RDMA RQ requires positive rq_id, qpn, rq_depth, and max_sges");
        }
        if (cqs_.count({config.endpoint, config.recv_cq_id}) == 0) {
            throw std::invalid_argument(
                "RDMA RQ references an unknown or cross-endpoint recv CQ");
        }
        const QueuePairId id{config.endpoint, config.rq_id};
        if (rqs_.count(id) != 0) {
            throw std::invalid_argument(
                "duplicate RQ identity in endpoint registry");
        }
        const EndpointQpn resp_qp{config.endpoint, config.qpn};
        if (responder_qps_.count(resp_qp) != 0) {
            throw std::invalid_argument(
                "responder QPN is already bound to an RQ or SRQ");
        }
        RqObject rq;
        rq.config = config;
        rqs_.emplace(id, std::move(rq));
        responder_qps_.emplace(
            resp_qp, ResponderTarget{RdmaWqKind::Receive, config.rq_id});
    }

    void registerSrq(const RdmaSrqConfig& config) {
        if (config.srq_id == 0 || config.srq_depth == 0
            || config.max_sges == 0 || config.lwm_limit >= config.srq_depth) {
            throw std::invalid_argument(
                "RDMA SRQ requires positive srq_id/depth/sges and lwm_limit < srq_depth");
        }
        if (cqs_.count({config.endpoint, config.recv_cq_id}) == 0) {
            throw std::invalid_argument(
                "RDMA SRQ references an unknown or cross-endpoint recv CQ");
        }
        const QueuePairId id{config.endpoint, config.srq_id};
        if (srqs_.count(id) != 0) {
            throw std::invalid_argument(
                "duplicate SRQ identity in endpoint registry");
        }
        SrqObject srq;
        srq.config = config;
        srq.lwm_armed = config.lwm_limit > 0;
        srqs_.emplace(id, std::move(srq));
    }

    void attachResponderQpToSrq(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::uint64_t srq_id) {
        if (qpn == 0) {
            throw std::invalid_argument("responder QPN must be nonzero");
        }
        if (srqs_.count({endpoint, srq_id}) == 0) {
            throw std::invalid_argument("unknown SRQ on endpoint");
        }
        const EndpointQpn resp_qp{endpoint, qpn};
        if (!responder_qps_
                 .emplace(
                     resp_qp,
                     ResponderTarget{RdmaWqKind::SharedReceive, srq_id})
                 .second) {
            throw std::invalid_argument(
                "responder QPN is already bound to an RQ or SRQ");
        }
    }

    void rearmSrqLimit(
        std::uint32_t endpoint,
        std::uint64_t srq_id,
        std::size_t lwm_limit) {
        SrqObject& srq = requireSrq(endpoint, srq_id);
        if (lwm_limit >= srq.config.srq_depth) {
            throw std::invalid_argument("SRQ lwm_limit must be < srq_depth");
        }
        srq.config.lwm_limit = lwm_limit;
        srq.lwm_armed = lwm_limit > 0;
    }

    RdmaPostResult postSend(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        const RdmaSendWr& wr,
        Picoseconds now_ps) {
        SqObject& sq = requireSq(endpoint, sq_id);
        if (sq.torn_down) {
            throw std::logic_error("cannot post to a torn-down RDMA SQ");
        }
        if (wr.ibverbs_entry_at_ps.has_value()
            && *wr.ibverbs_entry_at_ps > now_ps) {
            throw std::invalid_argument(
                "ibverbs_entry_at_ps cannot postdate posted_at_ps");
        }
        validateTransportMetadata(wr.transport_kind, wr.transport_object_id);
        const RdmaWqebbEncoding enc =
            computeSendWqebbEncoding(wr, sq.config.max_inline_bytes);
        observeTime(now_ps);
        if (fatal_) {
            return RdmaPostResult{RdmaPostStatus::Fatal, 0, {}, 0, {}};
        }
        if (sq.occupied_wr_entries + 1 > sq.config.sq_wr_depth
            || sq.occupied_wqebbs + enc.wqebb_count
                > sq.config.sq_wqebb_capacity) {
            ++sq.sq_full_rejections;
            evidence_.push_back(RdmaEvidenceEvent{
                RdmaEvidenceKind::SqFull,
                endpoint,
                sq_id,
                0,
                wr.wr_id,
                now_ps,
            });
            return RdmaPostResult{RdmaPostStatus::SqFull, 0, {}, 0, {}};
        }

        const WqeId gid = next_global_wqe_id_++;
        const std::uint64_t post_seq = sq.next_post_sequence++;
        const std::size_t wr_slot =
            static_cast<std::size_t>(sq.wr_producer_cursor % sq.config.sq_wr_depth);
        ++sq.wr_producer_cursor;

        std::vector<std::size_t> wqebb_slots;
        wqebb_slots.reserve(static_cast<std::size_t>(enc.wqebb_count));
        for (std::uint64_t k = 0; k < enc.wqebb_count; ++k) {
            wqebb_slots.push_back(static_cast<std::size_t>(
                (sq.wqebb_producer_cursor + k)
                % sq.config.sq_wqebb_capacity));
        }
        sq.wqebb_producer_cursor += enc.wqebb_count;

        RdmaWqeRecord rec;
        rec.global_wqe_id = gid;
        rec.key = RdmaWqeKey{endpoint, RdmaWqKind::Send, sq_id, post_seq};
        rec.cq_id = sq.config.send_cq_id;
        rec.qpn = sq.config.qpn;
        rec.destination_endpoint = wr.destination_endpoint;
        rec.destination_qpn = wr.destination_qpn;
        rec.wr_id = wr.wr_id;
        rec.flow_id = wr.flow_id;
        rec.flow_tag = wr.flow_tag;
        rec.opcode = wr.opcode;
        rec.signaled = wr.signaled;
        rec.inline_data = wr.inline_data;
        rec.fence = wr.fence;
        rec.solicited = wr.solicited;
        rec.payload_bytes = wr.payload_bytes;
        rec.imm_data = wr.imm_data;
        rec.invalidated_rkey = wr.invalidated_rkey;
        rec.wr_ring_slot = wr_slot;
        rec.wqebb_slots = wqebb_slots;
        rec.encoding = enc;
        rec.transport_kind = wr.transport_kind;
        rec.transport_object_id = wr.transport_object_id;
        rec.timeline.ibverbs_entry_at_ps = wr.ibverbs_entry_at_ps;
        rec.timeline.posted_at_ps = now_ps;
        rec.state = RdmaWqeState::Posted;

        wqe_index_by_key_.emplace(rec.key, wqes_.size());
        wqes_.push_back(rec);
        sq.sequence_to_wqe.push_back(gid);
        sq.unpublished.push_back(gid);
        ++sq.occupied_wr_entries;
        sq.occupied_wqebbs += static_cast<std::size_t>(enc.wqebb_count);
        ++sq.posted_wqes;
        sq.wr_high_watermark =
            std::max(sq.wr_high_watermark, sq.occupied_wr_entries);
        sq.wqebb_high_watermark =
            std::max(sq.wqebb_high_watermark, sq.occupied_wqebbs);

        return RdmaPostResult{
            RdmaPostStatus::Accepted, gid, rec.key, wr_slot, wqebb_slots};
    }

    RdmaPostChainResult postSendChain(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        const std::vector<RdmaSendWr>& chain,
        Picoseconds now_ps) {
        RdmaPostChainResult batch;
        batch.accepted.reserve(chain.size());
        for (std::size_t idx = 0; idx < chain.size(); ++idx) {
            RdmaPostResult res = postSend(endpoint, sq_id, chain[idx], now_ps);
            if (res.status != RdmaPostStatus::Accepted) {
                batch.status = res.status;
                batch.bad_wr_index = idx;
                break;
            }
            batch.accepted.push_back(std::move(res));
        }
        return batch;
    }

    RdmaPostResult postRecv(
        std::uint32_t endpoint,
        std::uint64_t rq_id,
        const RdmaRecvWr& wr,
        Picoseconds now_ps) {
        RqObject& rq = requireRq(endpoint, rq_id);
        if (rq.torn_down) {
            throw std::logic_error("cannot post to a torn-down RDMA RQ");
        }
        if (wr.ibverbs_entry_at_ps.has_value()
            && *wr.ibverbs_entry_at_ps > now_ps) {
            throw std::invalid_argument(
                "ibverbs_entry_at_ps cannot postdate posted_at_ps");
        }
        if (wr.sge_count > rq.config.max_sges
            || (wr.buffer_bytes > 0 && wr.sge_count == 0)) {
            throw std::invalid_argument("invalid RQ SGE count");
        }
        if (wr.forbidden_prebound_qpn.has_value()
            && *wr.forbidden_prebound_qpn != rq.config.qpn) {
            throw std::invalid_argument(
                "RQ receive WR names a conflicting QPN");
        }
        validateTransportMetadata(wr.transport_kind, wr.transport_object_id);
        observeTime(now_ps);
        if (fatal_) {
            return RdmaPostResult{RdmaPostStatus::Fatal, 0, {}, 0, {}};
        }
        if (rq.occupied_entries + 1 > rq.config.rq_depth) {
            ++rq.full_rejections;
            evidence_.push_back(RdmaEvidenceEvent{
                RdmaEvidenceKind::RqFull,
                endpoint,
                rq_id,
                0,
                wr.wr_id,
                now_ps,
            });
            return RdmaPostResult{RdmaPostStatus::RqFull, 0, {}, 0, {}};
        }
        const WqeId gid = next_global_wqe_id_++;
        const std::uint64_t post_seq = rq.next_post_sequence++;
        const std::size_t slot =
            static_cast<std::size_t>(rq.producer_cursor % rq.config.rq_depth);
        ++rq.producer_cursor;

        RdmaWqeRecord rec;
        rec.global_wqe_id = gid;
        rec.key = RdmaWqeKey{endpoint, RdmaWqKind::Receive, rq_id, post_seq};
        rec.cq_id = rq.config.recv_cq_id;
        rec.qpn = rq.config.qpn;
        rec.wr_id = wr.wr_id;
        rec.opcode = RdmaWqeOpcode::Recv;
        rec.signaled = true;
        rec.payload_bytes = wr.buffer_bytes;
        rec.wr_ring_slot = slot;
        rec.wqebb_slots = {slot};
        rec.transport_kind = wr.transport_kind;
        rec.transport_object_id = wr.transport_object_id;
        rec.timeline.ibverbs_entry_at_ps = wr.ibverbs_entry_at_ps;
        rec.timeline.posted_at_ps = now_ps;
        rec.state = RdmaWqeState::Posted;

        wqe_index_by_key_.emplace(rec.key, wqes_.size());
        wqes_.push_back(rec);
        rq.available.push_back(gid);
        ++rq.occupied_entries;
        ++rq.posted_wqes;
        rq.high_watermark = std::max(rq.high_watermark, rq.occupied_entries);
        return RdmaPostResult{
            RdmaPostStatus::Accepted, gid, rec.key, slot, {slot}};
    }

    RdmaPostChainResult postRecvChain(
        std::uint32_t endpoint,
        std::uint64_t rq_id,
        const std::vector<RdmaRecvWr>& chain,
        Picoseconds now_ps) {
        RdmaPostChainResult batch;
        batch.accepted.reserve(chain.size());
        for (std::size_t idx = 0; idx < chain.size(); ++idx) {
            RdmaPostResult res = postRecv(endpoint, rq_id, chain[idx], now_ps);
            if (res.status != RdmaPostStatus::Accepted) {
                batch.status = res.status;
                batch.bad_wr_index = idx;
                break;
            }
            batch.accepted.push_back(std::move(res));
        }
        return batch;
    }

    RdmaPostResult postSrqRecv(
        std::uint32_t endpoint,
        std::uint64_t srq_id,
        const RdmaRecvWr& wr,
        Picoseconds now_ps) {
        SrqObject& srq = requireSrq(endpoint, srq_id);
        if (srq.torn_down) {
            throw std::logic_error("cannot post to a torn-down RDMA SRQ");
        }
        if (wr.forbidden_prebound_qpn.has_value()
            || wr.transport_kind != "none" || wr.transport_object_id != 0) {
            throw std::invalid_argument(
                "SRQ receive WQE cannot pre-bind a QPN or transport at post time");
        }
        if (wr.ibverbs_entry_at_ps.has_value()
            && *wr.ibverbs_entry_at_ps > now_ps) {
            throw std::invalid_argument(
                "ibverbs_entry_at_ps cannot postdate posted_at_ps");
        }
        if (wr.sge_count > srq.config.max_sges
            || (wr.buffer_bytes > 0 && wr.sge_count == 0)) {
            throw std::invalid_argument("invalid SRQ SGE count");
        }
        observeTime(now_ps);
        if (fatal_) {
            return RdmaPostResult{RdmaPostStatus::Fatal, 0, {}, 0, {}};
        }
        if (srq.occupied_entries + 1 > srq.config.srq_depth) {
            ++srq.full_rejections;
            evidence_.push_back(RdmaEvidenceEvent{
                RdmaEvidenceKind::SrqFull,
                endpoint,
                srq_id,
                0,
                wr.wr_id,
                now_ps,
            });
            return RdmaPostResult{RdmaPostStatus::SrqFull, 0, {}, 0, {}};
        }
        const WqeId gid = next_global_wqe_id_++;
        const std::uint64_t post_seq = srq.next_post_sequence++;
        const std::size_t slot =
            static_cast<std::size_t>(srq.producer_cursor % srq.config.srq_depth);
        ++srq.producer_cursor;

        RdmaWqeRecord rec;
        rec.global_wqe_id = gid;
        rec.key =
            RdmaWqeKey{endpoint, RdmaWqKind::SharedReceive, srq_id, post_seq};
        rec.cq_id = srq.config.recv_cq_id;
        rec.qpn = std::nullopt;
        rec.wr_id = wr.wr_id;
        rec.opcode = RdmaWqeOpcode::Recv;
        rec.signaled = true;
        rec.payload_bytes = wr.buffer_bytes;
        rec.wr_ring_slot = slot;
        rec.wqebb_slots = {slot};
        rec.transport_kind = "none";
        rec.transport_object_id = 0;
        rec.timeline.ibverbs_entry_at_ps = wr.ibverbs_entry_at_ps;
        rec.timeline.posted_at_ps = now_ps;
        rec.state = RdmaWqeState::Posted;

        wqe_index_by_key_.emplace(rec.key, wqes_.size());
        wqes_.push_back(rec);
        srq.available.push_back(gid);
        ++srq.occupied_entries;
        ++srq.posted_wqes;
        srq.high_watermark = std::max(srq.high_watermark, srq.occupied_entries);
        return RdmaPostResult{
            RdmaPostStatus::Accepted, gid, rec.key, slot, {slot}};
    }

    RdmaPostChainResult postSrqRecvChain(
        std::uint32_t endpoint,
        std::uint64_t srq_id,
        const std::vector<RdmaRecvWr>& chain,
        Picoseconds now_ps) {
        RdmaPostChainResult batch;
        batch.accepted.reserve(chain.size());
        for (std::size_t idx = 0; idx < chain.size(); ++idx) {
            RdmaPostResult res =
                postSrqRecv(endpoint, srq_id, chain[idx], now_ps);
            if (res.status != RdmaPostStatus::Accepted) {
                batch.status = res.status;
                batch.bad_wr_index = idx;
                break;
            }
            batch.accepted.push_back(std::move(res));
        }
        return batch;
    }

    std::optional<Picoseconds> priorRetirementFloor(
        const SqObject& sq,
        std::uint64_t post_sequence) const {
        Picoseconds max_retired = 0;
        for (std::uint64_t seq = 1; seq < post_sequence; ++seq) {
            const RdmaWqeRecord& prev = wqe(sq.sequence_to_wqe[seq - 1]);
            if (!prev.timeline.transport_retired_at_ps.has_value()) {
                return std::nullopt;
            }
            max_retired =
                std::max(max_retired, *prev.timeline.transport_retired_at_ps);
        }
        return max_retired;
    }

    void releaseUnblockedFences(SqObject& sq) {
        while (!sq.awaiting_fence.empty()) {
            RdmaWqeRecord& rec = mutableWqe(sq.awaiting_fence.front());
            Picoseconds floor_ps = *rec.timeline.payload_ready_at_ps;
            if (rec.fence) {
                const auto prior_done =
                    priorRetirementFloor(sq, rec.key.post_sequence);
                if (!prior_done.has_value()) {
                    break;
                }
                floor_ps = std::max(floor_ps, *prior_done);
            }
            const Picoseconds sched_begin =
                std::max(floor_ps, sq.scheduler_cursor_ps);
            const Picoseconds admitted =
                checkedAdd(sched_begin, sq.config.scheduler_service_ps);
            sq.scheduler_cursor_ps = admitted;
            rec.timeline.admitted_at_ps = admitted;
            rec.state = RdmaWqeState::Doorbelled;
            sq.awaiting_fence.pop_front();
            sq.ready.push_back(rec.global_wqe_id);
        }
    }

    RdmaDoorbellResult ringDoorbell(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        Picoseconds now_ps) {
        SqObject& sq = requireSq(endpoint, sq_id);
        if (sq.torn_down) {
            throw std::logic_error("cannot ring doorbell on torn-down SQ");
        }
        observeTime(now_ps);
        if (sq.unpublished.empty()) {
            return RdmaDoorbellResult{0, 0, now_ps, now_ps};
        }
        if (fatal_) {
            throw std::logic_error("cannot ring doorbell after fatal error");
        }
        const std::uint64_t batch_id = sq.next_batch_id++;
        const std::size_t count = sq.unpublished.size();
        const Picoseconds observed_at = checkedAdd(
            std::max(now_ps, sq.doorbell_cursor_ps),
            sq.config.doorbell_service_ps);
        sq.doorbell_cursor_ps = observed_at;

        for (const WqeId gid : sq.unpublished) {
            RdmaWqeRecord& rec = mutableWqe(gid);
            const Picoseconds fetch_begin =
                std::max(observed_at, sq.fetch_cursor_ps);
            const Picoseconds fetch_dur = rec.encoding.wqebb_count
                * sq.config.wqe_fetch_per_wqebb_ps;
            const Picoseconds fetch_end = checkedAdd(fetch_begin, fetch_dur);
            sq.fetch_cursor_ps = fetch_end;

            Picoseconds data_base = fetch_end;
            if (sq.config.qpc_lookup_enabled) {
                const Picoseconds qpc_ready =
                    checkedAdd(fetch_end, sq.config.qpc_lookup_service_ps);
                rec.timeline.qpc_ready_at_ps = qpc_ready;
                data_base = qpc_ready;
            }
            Picoseconds payload_dma_ps = 0;
            if (!rec.inline_data && rec.payload_bytes > 0
                && rec.opcode != RdmaWqeOpcode::RdmaRead
                && rec.opcode != RdmaWqeOpcode::AtomicCmpAndSwp
                && rec.opcode != RdmaWqeOpcode::AtomicFetchAndAdd) {
                const std::uint64_t chunks =
                    (rec.payload_bytes + 63ULL) / 64ULL;
                payload_dma_ps = chunks * sq.config.payload_dma_per_64b_ps;
            }
            const Picoseconds payload_ready =
                checkedAdd(data_base, payload_dma_ps);

            rec.doorbell_batch_id = batch_id;
            rec.timeline.doorbelled_at_ps = now_ps;
            rec.timeline.doorbell_seen_at_ps = observed_at;
            rec.timeline.wqe_fetch_begin_at_ps = fetch_begin;
            rec.timeline.wqe_fetch_end_at_ps = fetch_end;
            rec.timeline.payload_ready_at_ps = payload_ready;

            bool blocked_by_fence = !sq.awaiting_fence.empty();
            Picoseconds floor_ps = payload_ready;
            if (!blocked_by_fence && rec.fence) {
                const auto prior_done =
                    priorRetirementFloor(sq, rec.key.post_sequence);
                if (!prior_done.has_value() || *prior_done > payload_ready) {
                    blocked_by_fence = true;
                } else {
                    floor_ps = std::max(floor_ps, *prior_done);
                }
            }
            if (blocked_by_fence) {
                rec.state = RdmaWqeState::AwaitingFence;
                sq.awaiting_fence.push_back(gid);
            } else {
                const Picoseconds sched_begin =
                    std::max(floor_ps, sq.scheduler_cursor_ps);
                const Picoseconds admitted =
                    checkedAdd(sched_begin, sq.config.scheduler_service_ps);
                sq.scheduler_cursor_ps = admitted;
                rec.timeline.admitted_at_ps = admitted;
                rec.state = RdmaWqeState::Doorbelled;
                sq.ready.push_back(gid);
            }
        }
        sq.unpublished.clear();
        ++sq.doorbells;
        sq.doorbelled_wqes += count;
        releaseUnblockedFences(sq);
        return RdmaDoorbellResult{batch_id, count, now_ps, observed_at};
    }

    void scheduleCqe(
        CqObject& cq,
        RdmaWqeRecord& rec,
        RdmaCompletionStatus status,
        bool is_responder,
        std::uint32_t cqe_qpn,
        std::uint32_t source_qpn,
        std::uint64_t completed_bytes,
        bool solicited,
        std::uint32_t imm_data,
        std::uint32_t inv_rkey,
        std::uint8_t syndrome,
        std::uint8_t vendor_syndrome,
        Picoseconds retired_at_ps) {
        RdmaNormalizedCqe cqe;
        cqe.endpoint = cq.config.endpoint;
        cqe.cq_id = cq.config.cq_id;
        cqe.cqe_sequence = cq.next_cqe_sequence++;
        cqe.global_wqe_id = rec.global_wqe_id;
        cqe.wqe_key = rec.key;
        cqe.wr_id = rec.wr_id;
        cqe.qpn = cqe_qpn;
        cqe.source_qpn = source_qpn;
        cqe.opcode = rec.opcode;
        cqe.is_responder = is_responder;
        cqe.status = status;
        cqe.valid_fields = kRdmaCqeValidWrId | kRdmaCqeValidQpn
            | kRdmaCqeValidOpcode | kRdmaCqeValidStatus
            | kRdmaCqeValidSyndrome | kRdmaCqeValidVendorSyndrome;
        if (is_responder) {
            cqe.flags |= kRdmaCqeFlagResponder;
            if (source_qpn != 0) {
                cqe.valid_fields |= kRdmaCqeValidSourceQpn;
            }
        }
        if (solicited) {
            cqe.flags |= kRdmaCqeFlagSolicited;
        }
        cqe.syndrome = syndrome;
        cqe.vendor_syndrome = vendor_syndrome;

        if (status == RdmaCompletionStatus::Success) {
            const bool valid_bytes = is_responder
                || rec.opcode == RdmaWqeOpcode::RdmaRead
                || rec.opcode == RdmaWqeOpcode::AtomicCmpAndSwp
                || rec.opcode == RdmaWqeOpcode::AtomicFetchAndAdd;
            if (valid_bytes) {
                cqe.valid_fields |= kRdmaCqeValidByteCount;
                cqe.byte_count = completed_bytes;
            }
            if (is_responder
                && (rec.opcode == RdmaWqeOpcode::SendWithImm
                    || rec.opcode == RdmaWqeOpcode::RdmaWriteWithImm
                    || imm_data != 0)) {
                if (imm_data != 0) {
                    cqe.valid_fields |= kRdmaCqeValidImmData;
                    cqe.imm_data = imm_data;
                }
            }
            if (is_responder && inv_rkey != 0) {
                cqe.valid_fields |= kRdmaCqeValidInvRkey;
                cqe.invalidated_rkey = inv_rkey;
            }
        }

        bool is_mini = false;
        if (cq.config.compression_mode
                == RdmaCqeCompressionMode::MiniCqeSameQueue
            && status == RdmaCompletionStatus::Success) {
            if (cq.compression_run_open && cq.run_wq_kind == rec.key.wq_kind
                && cq.run_wq_id == rec.key.wq_id
                && cq.run_mini_count < cq.max_mini_per_title) {
                is_mini = true;
                ++cq.run_mini_count;
            } else {
                cq.compression_run_open = true;
                cq.run_wq_kind = rec.key.wq_kind;
                cq.run_wq_id = rec.key.wq_id;
                cq.run_mini_count = 0;
            }
        } else {
            cq.compression_run_open = false;
            cq.run_mini_count = 0;
        }

        std::uint64_t write_bytes = cq.stride_bytes;
        if (is_mini) {
            cqe.flags |= kRdmaCqeFlagCompressedMini;
            write_bytes = kRdmaMiniCqeBytes;
        }
        cqe.physical_write_bytes = write_bytes;

        if (cq.config.pcie_binding.has_value()) {
            const RdmaCqPcieBinding& bind = *cq.config.pcie_binding;
            PcieFabric::Plan plan = bind.fabric->beginPlan();
            PcieTransactionRequest req;
            req.client_id = bind.client_id;
            req.client_token = cqe.cqe_sequence;
            req.service_class = PcieServiceClass::CqeWrite;
            req.operation = PcieOperation::PostedWrite;
            req.request_direction = PcieDirection::DeviceToHost;
            req.ordering = PcieOrdering::VisibilityDependency;
            req.path_id = bind.cq_memory_path_id;
            req.ordering_domain = bind.completion_ordering_domain;
            req.useful_bytes = write_bytes;
            req.transfer_bytes = write_bytes;
            req.first_byte_offset = static_cast<std::uint32_t>(
                (bind.first_byte_offset
                 + ((cqe.cqe_sequence - 1ULL) % cq.config.cq_depth)
                     * (cq.stride_bytes % 4096ULL))
                % 4096ULL);
            req.submitted_at_ps = retired_at_ps;
            cqe.visible_at_ps =
                bind.fabric->schedule(plan, req).completed_at_ps;
            bind.fabric->commit(std::move(plan));
        } else {
            const Picoseconds write_begin =
                std::max(retired_at_ps, cq.write_cursor_ps);
            cqe.visible_at_ps =
                checkedAdd(write_begin, cq.config.cqe_write_service_ps);
        }
        cq.write_cursor_ps = std::max(cq.write_cursor_ps, cqe.visible_at_ps);
        cq.pending.emplace(
            PendingCqeKey{cqe.visible_at_ps, cqe.cqe_sequence}, cqe);
    }

    void fireCqNotification(
        CqObject& cq,
        RdmaCqNotificationReason reason,
        Picoseconds fired_at_ps) {
        const bool solicited_only =
            cq.arm_state == RdmaCqArmState::ArmedSolicited;
        ++cq.notifications_emitted;
        cq_notifications_.push_back(RdmaCqNotificationEvent{
            cq.config.endpoint,
            cq.config.cq_id,
            ++next_notification_seq_,
            reason,
            solicited_only,
            cq.qualifying_since_arm,
            cq.armed_at_ps,
            fired_at_ps,
        });
        cq.arm_state = RdmaCqArmState::Disarmed;
        cq.qualifying_since_arm = 0;
        cq.moderation_deadline_ps.reset();
    }

    void checkCqModerationTimer(CqObject& cq, Picoseconds boundary_ps) {
        if (cq.arm_state != RdmaCqArmState::Disarmed
            && cq.moderation_deadline_ps.has_value()
            && *cq.moderation_deadline_ps <= boundary_ps) {
            const Picoseconds fire_ts = *cq.moderation_deadline_ps;
            fireCqNotification(
                cq, RdmaCqNotificationReason::PeriodTimer, fire_ts);
        }
    }

    std::size_t publishCqThrough(
        CqObject& cq,
        Picoseconds boundary_ps,
        bool include_boundary) {
        std::size_t published = 0;
        while (!cq.pending.empty()) {
            const Picoseconds vis_at = cq.pending.begin()->first.first;
            if (vis_at > boundary_ps
                || (!include_boundary && vis_at == boundary_ps)) {
                break;
            }
            checkCqModerationTimer(cq, vis_at);
            RdmaNormalizedCqe entry = cq.pending.begin()->second;
            cq.pending.erase(cq.pending.begin());
            RdmaWqeRecord& rec = mutableWqe(entry.global_wqe_id);
            if (cq.visible.size() == cq.config.cq_depth) {
                fatal_ = true;
                ++cq.overruns;
                rec.state = RdmaWqeState::Error;
                evidence_.push_back(RdmaEvidenceEvent{
                    RdmaEvidenceKind::CqOverrun,
                    cq.config.endpoint,
                    cq.config.cq_id,
                    rec.global_wqe_id,
                    rec.wr_id,
                    entry.visible_at_ps,
                });
                break;
            }
            entry.cq_producer_index = cq.logical_visible;
            entry.cq_slot = static_cast<std::size_t>(
                entry.cq_producer_index % cq.config.cq_depth);
            entry.owner_phase = static_cast<std::uint8_t>(
                (entry.cq_producer_index / cq.config.cq_depth) & 1ULL);
            rec.cqe_sequence = entry.cqe_sequence;
            rec.cq_producer_index = entry.cq_producer_index;
            rec.timeline.cqe_visible_at_ps = entry.visible_at_ps;
            rec.state = RdmaWqeState::CqeVisible;

            if ((entry.flags & kRdmaCqeFlagCompressedMini) != 0) {
                ++cq.mini_written;
            } else {
                ++cq.title_written;
            }
            cq.physical_bytes_written += entry.physical_write_bytes;
            cq.visible.push_back(entry);
            ++cq.logical_visible;
            cq.high_watermark =
                std::max(cq.high_watermark, cq.visible.size());
            ++published;

            if (cq.arm_state != RdmaCqArmState::Disarmed
                && entry.cqe_sequence > cq.notified_through_cqe_seq) {
                const bool qualifies =
                    cq.arm_state == RdmaCqArmState::ArmedAny
                    || (entry.flags & kRdmaCqeFlagSolicited) != 0;
                if (qualifies) {
                    cq.notified_through_cqe_seq = entry.cqe_sequence;
                    ++cq.qualifying_since_arm;
                    if (!cq.moderation_deadline_ps.has_value()
                        && cq.config.moderation_period_ps > 0) {
                        cq.moderation_deadline_ps = checkedAdd(
                            entry.visible_at_ps,
                            cq.config.moderation_period_ps);
                    }
                    if (cq.qualifying_since_arm
                        >= cq.config.moderation_max_count) {
                        fireCqNotification(
                            cq,
                            RdmaCqNotificationReason::CountThreshold,
                            entry.visible_at_ps);
                    } else if (cq.config.moderation_period_ps == 0) {
                        fireCqNotification(
                            cq,
                            RdmaCqNotificationReason::PeriodTimer,
                            entry.visible_at_ps);
                    }
                }
            }
        }
        if (include_boundary) {
            checkCqModerationTimer(cq, boundary_ps);
        } else if (boundary_ps > 0) {
            checkCqModerationTimer(cq, boundary_ps - 1);
        }
        return published;
    }

    void retireOrderedSq(SqObject& sq) {
        while (sq.next_retire_sequence <= sq.sequence_to_wqe.size()) {
            const WqeId gid = sq.sequence_to_wqe[sq.next_retire_sequence - 1];
            const auto out_it = sq.pending_outcomes.find(gid);
            if (out_it == sq.pending_outcomes.end()) {
                break;
            }
            const PendingNetworkOutcome outcome = out_it->second;
            sq.pending_outcomes.erase(out_it);
            RdmaWqeRecord& rec = mutableWqe(gid);
            const Picoseconds retired_at = std::max(
                outcome.event.event_time_ps, sq.retirement_cursor_ps);
            sq.retirement_cursor_ps = retired_at;

            RdmaCompletionStatus status = outcome.status;
            std::uint8_t req_syndrome = 0;
            std::uint8_t req_vendor_syndrome = 0;
            if (status == RdmaCompletionStatus::TransportError) {
                req_syndrome = 0x15;
                req_vendor_syndrome = 1;
            } else if (status == RdmaCompletionStatus::NetworkRejected) {
                req_syndrome = 0x16;
                req_vendor_syndrome = 2;
            }

            if (status == RdmaCompletionStatus::Success
                && consumesResponderRecv(rec.opcode)) {
                const EndpointQpn target_qp{
                    rec.destination_endpoint, rec.destination_qpn};
                const auto resp_it = responder_qps_.find(target_qp);
                if (resp_it == responder_qps_.end()) {
                    status = RdmaCompletionStatus::RnrRetryExceeded;
                    req_syndrome = 0x13;
                    req_vendor_syndrome = 3;
                    evidence_.push_back(RdmaEvidenceEvent{
                        RdmaEvidenceKind::RnrExhausted,
                        rec.destination_endpoint,
                        rec.destination_qpn,
                        rec.global_wqe_id,
                        rec.wr_id,
                        retired_at,
                    });
                } else if (resp_it->second.kind == RdmaWqKind::Receive) {
                    RqObject& rq = requireRq(
                        rec.destination_endpoint, resp_it->second.wq_id);
                    if (rq.available.empty()) {
                        status = RdmaCompletionStatus::RnrRetryExceeded;
                        req_syndrome = 0x13;
                        req_vendor_syndrome = 3;
                        evidence_.push_back(RdmaEvidenceEvent{
                            RdmaEvidenceKind::RnrExhausted,
                            rec.destination_endpoint,
                            rq.config.rq_id,
                            rec.global_wqe_id,
                            rec.wr_id,
                            retired_at,
                        });
                    } else {
                        const WqeId recv_gid = rq.available.front();
                        rq.available.pop_front();
                        RdmaWqeRecord& recv_rec = mutableWqe(recv_gid);
                        if (recv_rec.payload_bytes < rec.payload_bytes) {
                            status = RdmaCompletionStatus::TransportError;
                            req_syndrome = 0x15;
                            req_vendor_syndrome = 4;
                            recv_rec.timeline.network_outcome_at_ps = retired_at;
                            recv_rec.timeline.transport_retired_at_ps =
                                retired_at;
                            recv_rec.completion_status =
                                RdmaCompletionStatus::LocalLengthError;
                            recv_rec.state = RdmaWqeState::CompletionPending;
                            evidence_.push_back(RdmaEvidenceEvent{
                                RdmaEvidenceKind::LocalLengthError,
                                rec.destination_endpoint,
                                rq.config.rq_id,
                                recv_gid,
                                recv_rec.wr_id,
                                retired_at,
                            });
                            CqObject& recv_cq = requireCq(
                                rec.destination_endpoint,
                                rq.config.recv_cq_id);
                            scheduleCqe(
                                recv_cq,
                                recv_rec,
                                RdmaCompletionStatus::LocalLengthError,
                                true,
                                rec.destination_qpn,
                                *rec.qpn,
                                0,
                                false,
                                0,
                                0,
                                0x01,
                                4,
                                retired_at);
                        } else {
                            ++rq.matched_wqes;
                            completeResponderMatch(
                                rec,
                                recv_rec,
                                requireCq(
                                    rec.destination_endpoint,
                                    rq.config.recv_cq_id),
                                retired_at);
                        }
                    }
                } else {
                    SrqObject& srq = requireSrq(
                        rec.destination_endpoint, resp_it->second.wq_id);
                    if (srq.available.empty()) {
                        status = RdmaCompletionStatus::RnrRetryExceeded;
                        req_syndrome = 0x13;
                        req_vendor_syndrome = 3;
                        evidence_.push_back(RdmaEvidenceEvent{
                            RdmaEvidenceKind::RnrExhausted,
                            rec.destination_endpoint,
                            srq.config.srq_id,
                            rec.global_wqe_id,
                            rec.wr_id,
                            retired_at,
                        });
                    } else {
                        const WqeId recv_gid = srq.available.front();
                        srq.available.pop_front();
                        if (srq.lwm_armed
                            && srq.available.size() <= srq.config.lwm_limit) {
                            srq.lwm_armed = false;
                            srq_limit_events_.push_back(RdmaSrqLimitEvent{
                                srq.config.endpoint,
                                srq.config.srq_id,
                                srq.available.size(),
                                srq.config.lwm_limit,
                                retired_at,
                            });
                        }
                        RdmaWqeRecord& recv_rec = mutableWqe(recv_gid);
                        if (recv_rec.payload_bytes < rec.payload_bytes) {
                            status = RdmaCompletionStatus::TransportError;
                            req_syndrome = 0x15;
                            req_vendor_syndrome = 4;
                            recv_rec.timeline.network_outcome_at_ps = retired_at;
                            recv_rec.timeline.transport_retired_at_ps =
                                retired_at;
                            recv_rec.completion_status =
                                RdmaCompletionStatus::LocalLengthError;
                            recv_rec.state = RdmaWqeState::CompletionPending;
                            evidence_.push_back(RdmaEvidenceEvent{
                                RdmaEvidenceKind::LocalLengthError,
                                rec.destination_endpoint,
                                srq.config.srq_id,
                                recv_gid,
                                recv_rec.wr_id,
                                retired_at,
                            });
                            CqObject& recv_cq = requireCq(
                                rec.destination_endpoint,
                                srq.config.recv_cq_id);
                            scheduleCqe(
                                recv_cq,
                                recv_rec,
                                RdmaCompletionStatus::LocalLengthError,
                                true,
                                rec.destination_qpn,
                                *rec.qpn,
                                0,
                                false,
                                0,
                                0,
                                0x01,
                                4,
                                retired_at);
                        } else {
                            ++srq.matched_wqes;
                            completeResponderMatch(
                                rec,
                                recv_rec,
                                requireCq(
                                    rec.destination_endpoint,
                                    srq.config.recv_cq_id),
                                retired_at);
                        }
                    }
                }
            }

            rec.timeline.transport_retired_at_ps = retired_at;
            rec.completion_status = status;
            const bool requires_cqe =
                rec.signaled || status != RdmaCompletionStatus::Success;
            if (requires_cqe) {
                rec.state = RdmaWqeState::CompletionPending;
                CqObject& send_cq =
                    requireCq(sq.config.endpoint, sq.config.send_cq_id);
                scheduleCqe(
                    send_cq,
                    rec,
                    status,
                    false,
                    sq.config.qpn,
                    0,
                    rec.payload_bytes,
                    rec.solicited,
                    0,
                    0,
                    req_syndrome,
                    req_vendor_syndrome,
                    retired_at);
            } else {
                rec.state = RdmaWqeState::RetiredUnsignaled;
            }
            ++sq.next_retire_sequence;
        }
        releaseUnblockedFences(sq);
    }

    void completeResponderMatch(
        RdmaWqeRecord& send_rec,
        RdmaWqeRecord& recv_rec,
        CqObject& recv_cq,
        Picoseconds matched_at_ps) {
        const std::uint32_t dest_qpn = send_rec.destination_qpn;
        const std::uint64_t bytes = send_rec.payload_bytes;
        rx_matches_.push_back(RdmaRxMatchRecord{
            send_rec.key, recv_rec.key, matched_at_ps, dest_qpn, bytes});
        send_rec.matched_peer_key = recv_rec.key;
        send_rec.matched_qpn = dest_qpn;
        send_rec.matched_bytes = bytes;
        send_rec.timeline.matched_at_ps = matched_at_ps;

        recv_rec.matched_peer_key = send_rec.key;
        recv_rec.matched_qpn = dest_qpn;
        recv_rec.matched_bytes = bytes;
        recv_rec.timeline.matched_at_ps = matched_at_ps;
        recv_rec.timeline.network_outcome_at_ps = matched_at_ps;
        recv_rec.timeline.transport_retired_at_ps = matched_at_ps;
        recv_rec.completion_status = RdmaCompletionStatus::Success;
        recv_rec.state = RdmaWqeState::CompletionPending;

        const std::uint32_t imm =
            (send_rec.opcode == RdmaWqeOpcode::SendWithImm
             || send_rec.opcode == RdmaWqeOpcode::RdmaWriteWithImm)
            ? send_rec.imm_data
            : 0;
        const std::uint32_t inv =
            send_rec.opcode == RdmaWqeOpcode::SendWithInv
            ? send_rec.invalidated_rkey
            : 0;
        scheduleCqe(
            recv_cq,
            recv_rec,
            RdmaCompletionStatus::Success,
            true,
            dest_qpn,
            *send_rec.qpn,
            bytes,
            send_rec.solicited,
            imm,
            inv,
            0,
            0,
            matched_at_ps);
    }

    void onNetworkEvent(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        const NetworkEvent& event) {
        SqObject& sq = requireSq(endpoint, sq_id);
        observeTime(event.event_time_ps);
        if (event.abi_version != sq.port_caps.abi_version) {
            throw std::invalid_argument("RDMA SQ network event ABI mismatch");
        }
        if (event.scope == NetworkEventScope::PacketAttempt) {
            const auto ext_it = sq.inflight.find(event.parent_token);
            if (ext_it == sq.inflight.end() || ext_it->second != event.wqe_id) {
                throw std::logic_error("unknown RDMA packet-attempt parent");
            }
            RdmaWqeRecord& rec = mutableWqe(event.wqe_id);
            if (event.kind == NetworkEventKind::PacketTxStarted) {
                if (!sq.seen_tokens.insert(event.token).second) {
                    throw std::logic_error("duplicate packet-attempt token");
                }
                sq.live_packet_attempts.emplace(event.token, event.wqe_id);
                if (event.packet_kind == NetworkPacketKind::Data
                    || event.packet_kind == NetworkPacketKind::Retransmission) {
                    if (!rec.timeline.first_packet_at_ps.has_value()) {
                        rec.timeline.first_packet_at_ps = event.event_time_ps;
                    }
                    rec.timeline.last_packet_at_ps = event.event_time_ps;
                }
                return;
            }
            if (event.kind == NetworkEventKind::Delivered
                || event.kind == NetworkEventKind::Dropped) {
                sq.live_packet_attempts.erase(event.token);
            }
            return;
        }
        if (event.scope != NetworkEventScope::FlowExtent) {
            return;
        }
        const auto inf_it = sq.inflight.find(event.token);
        if (inf_it == sq.inflight.end() || inf_it->second != event.wqe_id) {
            throw std::logic_error("unknown RDMA flow-extent token");
        }
        sq.inflight.erase(inf_it);
        RdmaWqeRecord& rec = mutableWqe(event.wqe_id);
        rec.timeline.network_outcome_at_ps = event.event_time_ps;
        rec.state = RdmaWqeState::AwaitingOrderedRetirement;
        RdmaCompletionStatus status = RdmaCompletionStatus::Success;
        if (event.kind == NetworkEventKind::Dropped) {
            status = RdmaCompletionStatus::TransportError;
            evidence_.push_back(RdmaEvidenceEvent{
                RdmaEvidenceKind::NetworkDrop,
                endpoint,
                sq_id,
                rec.global_wqe_id,
                rec.wr_id,
                event.event_time_ps,
            });
        }
        sq.pending_outcomes.emplace(
            rec.global_wqe_id, PendingNetworkOutcome{event, status});
        retireOrderedSq(sq);
    }

    std::size_t progress(Picoseconds now_ps) {
        observeTime(now_ps);
        if (fatal_) {
            return 0;
        }
        std::size_t changes = 0;
        for (auto& [id, cq] : cqs_) {
            static_cast<void>(id);
            changes += publishCqThrough(cq, now_ps, true);
            if (fatal_) {
                return changes;
            }
        }
        for (auto& [id, sq] : sqs_) {
            static_cast<void>(id);
            if (sq.torn_down) {
                continue;
            }
            releaseUnblockedFences(sq);
            if (sq.network_blocked) {
                if (!sq.network_retry_at_ps.has_value()
                    || now_ps < *sq.network_retry_at_ps) {
                    continue;
                }
                sq.network_blocked = false;
                sq.network_retry_at_ps.reset();
            }
            while (!sq.ready.empty()) {
                RdmaWqeRecord& rec = mutableWqe(sq.ready.front());
                if (!rec.timeline.admitted_at_ps.has_value()
                    || *rec.timeline.admitted_at_ps > now_ps) {
                    break;
                }
                NetworkTxDescriptor desc;
                desc.abi_version = sq.port_caps.abi_version;
                desc.wqe_id = rec.global_wqe_id;
                desc.wr_id = rec.wr_id;
                desc.flow_id = rec.flow_id;
                desc.flow_tag = rec.flow_tag;
                desc.policy_context_token = sq.config.policy_context_token;
                desc.source = sq.config.endpoint;
                desc.destination = rec.destination_endpoint;
                desc.qpn = sq.config.qpn;
                desc.traffic_class = 0;
                desc.payload_bytes = rec.payload_bytes;
                desc.eligible_at_ps = *rec.timeline.admitted_at_ps;

                const NetworkSubmitResult res =
                    sq.config.network_port->trySubmit(desc, now_ps);
                if (res.status == NetworkSubmitStatus::Busy) {
                    sq.network_blocked = true;
                    sq.network_retry_at_ps = res.retry_at_ps;
                    break;
                }
                if (res.status == NetworkSubmitStatus::Accepted) {
                    if (res.token == 0
                        || !sq.seen_tokens.insert(res.token).second) {
                        throw std::logic_error(
                            "NetworkPort returned invalid or duplicate token");
                    }
                    sq.ready.pop_front();
                    rec.network_token = res.token;
                    rec.timeline.network_accepted_at_ps = now_ps;
                    rec.state = RdmaWqeState::InFlight;
                    sq.inflight.emplace(res.token, rec.global_wqe_id);
                    ++changes;
                    continue;
                }
                if (res.status == NetworkSubmitStatus::Rejected) {
                    sq.ready.pop_front();
                    rec.timeline.network_outcome_at_ps = now_ps;
                    rec.state = RdmaWqeState::AwaitingOrderedRetirement;
                    evidence_.push_back(RdmaEvidenceEvent{
                        RdmaEvidenceKind::NetworkRejected,
                        sq.config.endpoint,
                        sq.config.sq_id,
                        rec.global_wqe_id,
                        rec.wr_id,
                        now_ps,
                    });
                    NetworkEvent ev;
                    ev.kind = NetworkEventKind::Dropped;
                    ev.wqe_id = rec.global_wqe_id;
                    ev.event_time_ps = now_ps;
                    sq.pending_outcomes.emplace(
                        rec.global_wqe_id,
                        PendingNetworkOutcome{
                            ev, RdmaCompletionStatus::NetworkRejected});
                    retireOrderedSq(sq);
                    ++changes;
                    continue;
                }
                throw std::logic_error("invalid NetworkSubmitStatus");
            }
        }
        for (auto& [id, cq] : cqs_) {
            static_cast<void>(id);
            changes += publishCqThrough(cq, now_ps, true);
            if (fatal_) {
                return changes;
            }
        }
        return changes;
    }

    void armCq(
        std::uint32_t endpoint,
        std::uint64_t cq_id,
        bool solicited_only,
        Picoseconds now_ps) {
        CqObject& cq = requireCq(endpoint, cq_id);
        observeTime(now_ps);
        if (!fatal_) {
            publishCqThrough(cq, now_ps, true);
        }
        cq.arm_state = solicited_only
            ? RdmaCqArmState::ArmedSolicited
            : RdmaCqArmState::ArmedAny;
        cq.armed_at_ps = now_ps;
        cq.qualifying_since_arm = 0;
        cq.moderation_deadline_ps.reset();

        // Verbs rule: if an unnotified qualifying CQE is already visible in the
        // CQ, count it immediately toward notification.
        for (const RdmaNormalizedCqe& entry : cq.visible) {
            if (entry.cqe_sequence <= cq.notified_through_cqe_seq) {
                continue;
            }
            const bool qualifies = !solicited_only
                || (entry.flags & kRdmaCqeFlagSolicited) != 0;
            if (qualifies) {
                cq.notified_through_cqe_seq = entry.cqe_sequence;
                ++cq.qualifying_since_arm;
            }
        }
        if (cq.qualifying_since_arm > 0) {
            fireCqNotification(
                cq, RdmaCqNotificationReason::ImmediateExistingCqe, now_ps);
        }
    }

    void reclaimSqThrough(
        SqObject& sq,
        std::uint64_t target_sequence,
        Picoseconds now_ps,
        RdmaSqReclaimReason terminal_reason,
        std::optional<std::uint64_t> polled_by_sequence) {
        while (sq.reclaimed_through_sequence < target_sequence) {
            const std::uint64_t seq = sq.reclaimed_through_sequence + 1ULL;
            RdmaWqeRecord& rec = mutableWqe(sq.sequence_to_wqe[seq - 1]);
            if (!rec.timeline.transport_retired_at_ps.has_value()) {
                throw std::logic_error("cannot reclaim unretired SQ WQE");
            }
            if (!rec.timeline.reclaimed_at_ps.has_value()) {
                rec.timeline.reclaimed_at_ps = now_ps;
                if (seq == target_sequence) {
                    rec.sq_reclaim_reason = terminal_reason;
                } else {
                    rec.sq_reclaim_reason = polled_by_sequence.has_value()
                        ? RdmaSqReclaimReason::LaterSignaledCqPoll
                        : terminal_reason;
                    rec.reclaimed_by_post_sequence = polled_by_sequence;
                }
                if (rec.state != RdmaWqeState::Completed
                    && rec.state != RdmaWqeState::Error) {
                    rec.state = RdmaWqeState::Reclaimed;
                }
                --sq.occupied_wr_entries;
                sq.occupied_wqebbs -=
                    static_cast<std::size_t>(rec.encoding.wqebb_count);
                ++sq.reclaimed_wqes;
            }
            ++sq.reclaimed_through_sequence;
        }
    }

    std::vector<RdmaNormalizedCqe> pollCq(
        std::uint32_t endpoint,
        std::uint64_t cq_id,
        std::size_t max_entries,
        Picoseconds now_ps) {
        CqObject& cq = requireCq(endpoint, cq_id);
        observeTime(now_ps);
        if (!fatal_) {
            publishCqThrough(cq, now_ps, false);
        }
        std::vector<RdmaNormalizedCqe> out;
        while (out.size() < max_entries && !cq.visible.empty()) {
            RdmaNormalizedCqe entry = cq.visible.front();
            cq.visible.pop_front();
            ++cq.logical_polled;
            entry.polled_at_ps = now_ps;
            entry.cq_consume_sequence = cq.logical_polled;

            RdmaWqeRecord& rec = mutableWqe(entry.global_wqe_id);
            rec.timeline.polled_at_ps = now_ps;
            rec.cq_consume_sequence = entry.cq_consume_sequence;
            rec.state = RdmaWqeState::Completed;

            if (rec.key.wq_kind == RdmaWqKind::Send) {
                SqObject& sq = requireSq(rec.key.endpoint, rec.key.wq_id);
                reclaimSqThrough(
                    sq,
                    rec.key.post_sequence,
                    now_ps,
                    RdmaSqReclaimReason::SignaledCqPoll,
                    rec.key.post_sequence);
            } else if (rec.key.wq_kind == RdmaWqKind::Receive) {
                RqObject& rq = requireRq(rec.key.endpoint, rec.key.wq_id);
                rec.timeline.reclaimed_at_ps = now_ps;
                --rq.occupied_entries;
                ++rq.reclaimed_wqes;
            } else {
                SrqObject& srq = requireSrq(rec.key.endpoint, rec.key.wq_id);
                rec.timeline.reclaimed_at_ps = now_ps;
                --srq.occupied_entries;
                ++srq.reclaimed_wqes;
            }
            out.push_back(entry);
        }
        if (cq.visible.empty() && cq.pending.empty()) {
            cq.compression_run_open = false;
            cq.run_mini_count = 0;
        }
        return out;
    }

    std::size_t drainUnsignaledTail(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        Picoseconds now_ps) {
        SqObject& sq = requireSq(endpoint, sq_id);
        observeTime(now_ps);
        if (!sq.unpublished.empty() || !sq.awaiting_fence.empty()
            || !sq.ready.empty() || !sq.inflight.empty()
            || !sq.pending_outcomes.empty()) {
            throw std::logic_error(
                "cannot drain unsignaled tail while SQ has active or unretired work");
        }
        for (std::uint64_t seq = sq.reclaimed_through_sequence + 1ULL;
             seq <= sq.sequence_to_wqe.size();
             ++seq) {
            const RdmaWqeRecord& rec = wqe(sq.sequence_to_wqe[seq - 1]);
            if (rec.state != RdmaWqeState::RetiredUnsignaled) {
                throw std::logic_error(
                    "drainUnsignaledTail requires an all-unsignaled retired tail without unpolled CQEs");
            }
        }
        const std::uint64_t before = sq.reclaimed_through_sequence;
        reclaimSqThrough(
            sq,
            sq.sequence_to_wqe.size(),
            now_ps,
            RdmaSqReclaimReason::ModeledDrain,
            std::nullopt);
        return static_cast<std::size_t>(sq.reclaimed_through_sequence - before);
    }

    std::size_t teardownSq(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        Picoseconds now_ps) {
        SqObject& sq = requireSq(endpoint, sq_id);
        observeTime(now_ps);
        if (sq.torn_down) {
            throw std::logic_error("RDMA SQ is already torn down");
        }
        if (!sq.unpublished.empty() || !sq.awaiting_fence.empty()
            || !sq.ready.empty() || !sq.inflight.empty()
            || !sq.pending_outcomes.empty()) {
            throw std::logic_error(
                "cannot tear down non-quiescent RDMA SQ with active work");
        }
        for (std::uint64_t seq = sq.reclaimed_through_sequence + 1ULL;
             seq <= sq.sequence_to_wqe.size();
             ++seq) {
            const RdmaWqeRecord& rec = wqe(sq.sequence_to_wqe[seq - 1]);
            if (rec.state != RdmaWqeState::RetiredUnsignaled) {
                throw std::logic_error(
                    "cannot tear down RDMA SQ with unpolled CQE work");
            }
        }
        const std::uint64_t before = sq.reclaimed_through_sequence;
        reclaimSqThrough(
            sq,
            sq.sequence_to_wqe.size(),
            now_ps,
            RdmaSqReclaimReason::QpTeardown,
            std::nullopt);
        sq.torn_down = true;
        return static_cast<std::size_t>(sq.reclaimed_through_sequence - before);
    }

    void teardownRq(
        std::uint32_t endpoint,
        std::uint64_t rq_id,
        Picoseconds now_ps) {
        RqObject& rq = requireRq(endpoint, rq_id);
        observeTime(now_ps);
        if (rq.torn_down || rq.occupied_entries != 0) {
            throw std::logic_error(
                "cannot tear down non-quiescent or already torn-down RDMA RQ");
        }
        rq.torn_down = true;
    }

    void teardownSrq(
        std::uint32_t endpoint,
        std::uint64_t srq_id,
        Picoseconds now_ps) {
        SrqObject& srq = requireSrq(endpoint, srq_id);
        observeTime(now_ps);
        if (srq.torn_down || srq.occupied_entries != 0) {
            throw std::logic_error(
                "cannot tear down non-quiescent or already torn-down RDMA SRQ");
        }
        srq.torn_down = true;
    }

    std::optional<Picoseconds> nextEventTime() const {
        if (fatal_) {
            return std::nullopt;
        }
        std::optional<Picoseconds> best;
        const auto consider = [this, &best](Picoseconds candidate) {
            const Picoseconds clamped = std::max(candidate, last_time_ps_);
            if (!best.has_value() || clamped < *best) {
                best = clamped;
            }
        };
        for (const auto& [id, cq] : cqs_) {
            static_cast<void>(id);
            if (!cq.pending.empty()) {
                consider(cq.pending.begin()->first.first);
            }
            if (cq.arm_state != RdmaCqArmState::Disarmed
                && cq.moderation_deadline_ps.has_value()) {
                consider(*cq.moderation_deadline_ps);
            }
        }
        for (const auto& [id, sq] : sqs_) {
            static_cast<void>(id);
            if (sq.torn_down || sq.ready.empty()) {
                continue;
            }
            const RdmaWqeRecord& rec = wqe(sq.ready.front());
            Picoseconds t = *rec.timeline.admitted_at_ps;
            if (sq.network_blocked) {
                if (!sq.network_retry_at_ps.has_value()) {
                    continue;
                }
                t = std::max(t, *sq.network_retry_at_ps);
            }
            consider(t);
        }
        return best;
    }

    bool hasPendingPhysicalWork() const noexcept {
        if (fatal_) {
            return true;
        }
        for (const auto& [id, cq] : cqs_) {
            static_cast<void>(id);
            if (!cq.pending.empty() || !cq.visible.empty()) {
                return true;
            }
        }
        for (const auto& [id, sq] : sqs_) {
            static_cast<void>(id);
            if (!sq.unpublished.empty() || !sq.awaiting_fence.empty()
                || !sq.ready.empty() || !sq.inflight.empty()
                || !sq.live_packet_attempts.empty()
                || !sq.pending_outcomes.empty()) {
                return true;
            }
        }
        return false;
    }

    bool quiescent() const noexcept {
        if (fatal_ || hasPendingPhysicalWork()) {
            return false;
        }
        for (const auto& [id, sq] : sqs_) {
            static_cast<void>(id);
            if (sq.occupied_wr_entries != 0 || sq.occupied_wqebbs != 0) {
                return false;
            }
        }
        for (const auto& [id, rq] : rqs_) {
            static_cast<void>(id);
            if (rq.occupied_entries != 0) {
                return false;
            }
        }
        for (const auto& [id, srq] : srqs_) {
            static_cast<void>(id);
            if (srq.occupied_entries != 0) {
                return false;
            }
        }
        return true;
    }

    bool fatal() const noexcept { return fatal_; }

    RdmaCqRuntimeStats cqStats(
        std::uint32_t endpoint,
        std::uint64_t cq_id) const {
        const CqObject& cq = requireCq(endpoint, cq_id);
        return RdmaCqRuntimeStats{
            cq.config.endpoint,
            cq.config.cq_id,
            cq.config.cq_depth,
            cq.visible.size(),
            cq.high_watermark,
            cq.logical_visible,
            cq.logical_polled,
            cq.title_written,
            cq.mini_written,
            cq.physical_bytes_written,
            cq.notifications_emitted,
            cq.overruns,
            cq.arm_state,
        };
    }

    RdmaSqRuntimeStats sqStats(
        std::uint32_t endpoint,
        std::uint64_t sq_id) const {
        const SqObject& sq = requireSq(endpoint, sq_id);
        return RdmaSqRuntimeStats{
            sq.config.endpoint,
            sq.config.sq_id,
            sq.occupied_wr_entries,
            sq.occupied_wqebbs,
            sq.wr_high_watermark,
            sq.wqebb_high_watermark,
            sq.posted_wqes,
            sq.doorbells,
            sq.doorbelled_wqes,
            sq.reclaimed_wqes,
            sq.sq_full_rejections,
            sq.torn_down,
        };
    }

    RdmaReceiveQueueRuntimeStats rqStats(
        std::uint32_t endpoint,
        std::uint64_t rq_id) const {
        const RqObject& rq = requireRq(endpoint, rq_id);
        return RdmaReceiveQueueRuntimeStats{
            rq.config.endpoint,
            RdmaWqKind::Receive,
            rq.config.rq_id,
            rq.occupied_entries,
            rq.high_watermark,
            rq.posted_wqes,
            rq.matched_wqes,
            rq.reclaimed_wqes,
            rq.full_rejections,
            rq.torn_down,
        };
    }

    RdmaReceiveQueueRuntimeStats srqStats(
        std::uint32_t endpoint,
        std::uint64_t srq_id) const {
        const SrqObject& srq = requireSrq(endpoint, srq_id);
        return RdmaReceiveQueueRuntimeStats{
            srq.config.endpoint,
            RdmaWqKind::SharedReceive,
            srq.config.srq_id,
            srq.occupied_entries,
            srq.high_watermark,
            srq.posted_wqes,
            srq.matched_wqes,
            srq.reclaimed_wqes,
            srq.full_rejections,
            srq.torn_down,
        };
    }

    const std::vector<RdmaWqeRecord>& wqeRecords() const noexcept {
        return wqes_;
    }

    const RdmaWqeRecord& wqeByKey(const RdmaWqeKey& key) const {
        const auto it = wqe_index_by_key_.find(key);
        if (it == wqe_index_by_key_.end()) {
            throw std::out_of_range("unknown RDMA WQE key");
        }
        return wqes_[it->second];
    }

    const std::vector<RdmaRxMatchRecord>& rxMatches() const noexcept {
        return rx_matches_;
    }

    const std::vector<RdmaCqNotificationEvent>&
    cqNotifications() const noexcept {
        return cq_notifications_;
    }

    const std::vector<RdmaSrqLimitEvent>& srqLimitEvents() const noexcept {
        return srq_limit_events_;
    }

    const std::vector<RdmaEvidenceEvent>& evidence() const noexcept {
        return evidence_;
    }

    void validateInvariants() const {
        for (const auto& [id, cq] : cqs_) {
            static_cast<void>(id);
            if (cq.visible.size() > cq.config.cq_depth) {
                throw std::logic_error("RDMA CQ visible depth exceeds capacity");
            }
            if (cq.logical_visible - cq.logical_polled != cq.visible.size()) {
                throw std::logic_error(
                    "RDMA CQ producer/consumer counters disagree");
            }
            if (cq.title_written + cq.mini_written != cq.logical_visible) {
                throw std::logic_error(
                    "RDMA CQ title + mini count disagrees with logical CQEs");
            }
        }
        for (const auto& [id, sq] : sqs_) {
            static_cast<void>(id);
            if (sq.occupied_wr_entries > sq.config.sq_wr_depth
                || sq.occupied_wqebbs > sq.config.sq_wqebb_capacity) {
                throw std::logic_error("RDMA SQ occupancy exceeds capacity");
            }
            if (sq.posted_wqes - sq.reclaimed_wqes != sq.occupied_wr_entries) {
                throw std::logic_error("RDMA SQ WR conservation failed");
            }
        }
        for (const auto& [id, rq] : rqs_) {
            static_cast<void>(id);
            if (rq.occupied_entries > rq.config.rq_depth
                || rq.posted_wqes - rq.reclaimed_wqes != rq.occupied_entries) {
                throw std::logic_error("RDMA RQ conservation failed");
            }
        }
        for (const auto& [id, srq] : srqs_) {
            static_cast<void>(id);
            if (srq.occupied_entries > srq.config.srq_depth
                || srq.posted_wqes - srq.reclaimed_wqes
                    != srq.occupied_entries) {
                throw std::logic_error("RDMA SRQ conservation failed");
            }
        }
        for (const RdmaWqeRecord& rec : wqes_) {
            static_cast<void>(rec.timeline.derivedStartLatencyPs());
            if (rec.key.wq_kind == RdmaWqKind::SharedReceive
                && (rec.qpn.has_value() || rec.transport_kind != "none"
                    || rec.transport_object_id != 0)) {
                throw std::logic_error(
                    "SRQ WQE violated post-time unbound QPN/transport rule");
            }
        }
    }

    std::string renderBookkeepingV2Json(
        const std::string& session_id,
        const std::optional<std::string>& hardware_config_sha256) const {
        if (!isNonblank(session_id)) {
            throw std::invalid_argument("session_id must be nonblank");
        }
        if (hardware_config_sha256.has_value()
            && !isSha256Hex(*hardware_config_sha256)) {
            throw std::invalid_argument(
                "hardware_config_sha256 must be lowercase 64-hex SHA-256");
        }
        validateInvariants();
        if (!quiescent()) {
            throw std::logic_error(
                "RDMA bookkeeping v2 projection requires nonfatal quiescence");
        }

        const auto key_json = [&session_id](const RdmaWqeKey& k) {
            return jsonObject({
                {"endpoint", jsonInt(k.endpoint)},
                {"post_sequence", jsonInt(k.post_sequence)},
                {"session_id", jsonString(session_id)},
                {"wq_id", jsonInt(k.wq_id)},
                {"wq_kind", jsonString(toString(k.wq_kind))},
            });
        };

        std::vector<std::string> wqe_jsons;
        wqe_jsons.reserve(wqes_.size());
        for (const RdmaWqeRecord& rec : wqes_) {
            if (!rec.completion_status.has_value()
                || !rec.timeline.transport_retired_at_ps.has_value()
                || !rec.timeline.reclaimed_at_ps.has_value()) {
                throw std::logic_error(
                    "quiescent RDMA WQE lacks terminal status or reclamation");
            }
            const std::optional<Picoseconds> sq_reclaimed =
                rec.key.wq_kind == RdmaWqKind::Send
                ? rec.timeline.reclaimed_at_ps
                : std::nullopt;
            const std::optional<std::string> reclaim_reason =
                rec.sq_reclaim_reason.has_value()
                ? std::optional<std::string>(toString(*rec.sq_reclaim_reason))
                : std::nullopt;
            const std::string timeline_json = jsonObject({
                {"admitted_at_ps", jsonOptInt(rec.timeline.admitted_at_ps)},
                {"cqe_visible_at_ps",
                 jsonOptInt(rec.timeline.cqe_visible_at_ps)},
                {"derived_start_latency_ps",
                 jsonOptInt(rec.timeline.derivedStartLatencyPs())},
                {"doorbell_seen_at_ps",
                 jsonOptInt(rec.timeline.doorbell_seen_at_ps)},
                {"doorbelled_at_ps",
                 jsonOptInt(rec.timeline.doorbelled_at_ps)},
                {"first_packet_at_ps",
                 jsonOptInt(rec.timeline.first_packet_at_ps)},
                {"ibverbs_entry_at_ps",
                 jsonOptInt(rec.timeline.ibverbs_entry_at_ps)},
                {"last_packet_at_ps",
                 jsonOptInt(rec.timeline.last_packet_at_ps)},
                {"matched_at_ps", jsonOptInt(rec.timeline.matched_at_ps)},
                {"network_accepted_at_ps",
                 jsonOptInt(rec.timeline.network_accepted_at_ps)},
                {"network_outcome_at_ps",
                 jsonOptInt(rec.timeline.network_outcome_at_ps)},
                {"polled_at_ps", jsonOptInt(rec.timeline.polled_at_ps)},
                {"posted_at_ps", jsonInt(rec.timeline.posted_at_ps)},
                {"qpc_ready_at_ps", jsonOptInt(rec.timeline.qpc_ready_at_ps)},
                {"reclaimed_at_ps", jsonOptInt(rec.timeline.reclaimed_at_ps)},
                {"sq_reclaimed_at_ps", jsonOptInt(sq_reclaimed)},
                {"transport_retired_at_ps",
                 jsonOptInt(rec.timeline.transport_retired_at_ps)},
                {"wqe_fetch_begin_at_ps",
                 jsonOptInt(rec.timeline.wqe_fetch_begin_at_ps)},
                {"wqe_fetch_end_at_ps",
                 jsonOptInt(rec.timeline.wqe_fetch_end_at_ps)},
            });
            wqe_jsons.push_back(jsonObject({
                {"completion_status",
                 jsonString(bookkeepingStatusName(*rec.completion_status))},
                {"cq_consume_sequence", jsonOptInt(rec.cq_consume_sequence)},
                {"cq_id", jsonInt(rec.cq_id)},
                {"cq_producer_index", jsonOptInt(rec.cq_producer_index)},
                {"cqe_sequence", jsonOptInt(rec.cqe_sequence)},
                {"destination", jsonInt(rec.destination_endpoint)},
                {"fence", jsonBool(rec.fence)},
                {"flow_id", jsonInt(rec.flow_id)},
                {"flow_tag", jsonInt(rec.flow_tag)},
                {"inline_data", jsonBool(rec.inline_data)},
                {"key", key_json(rec.key)},
                {"opcode", jsonString(bookkeepingOpcodeName(rec.opcode))},
                {"payload_bytes", jsonInt(rec.payload_bytes)},
                {"qpn", jsonOptInt(rec.qpn)},
                {"reclaimed_by_post_sequence",
                 jsonOptInt(rec.reclaimed_by_post_sequence)},
                {"signaled", jsonBool(rec.signaled)},
                {"source", jsonInt(rec.key.endpoint)},
                {"sq_reclaim_reason", jsonOptString(reclaim_reason)},
                {"state", jsonString(toString(rec.state))},
                {"timeline", timeline_json},
                {"transport_kind", jsonString(rec.transport_kind)},
                {"transport_object_id", jsonInt(rec.transport_object_id)},
                {"wqebb_count", jsonInt(rec.encoding.wqebb_count)},
                {"wqe_id", jsonInt(rec.global_wqe_id)},
                {"wr_id", jsonInt(rec.wr_id)},
            }));
        }

        std::vector<std::string> match_jsons;
        match_jsons.reserve(rx_matches_.size());
        for (const RdmaRxMatchRecord& m : rx_matches_) {
            match_jsons.push_back(jsonObject({
                {"matched_at_ps", jsonInt(m.matched_at_ps)},
                {"matched_bytes", jsonInt(m.matched_bytes)},
                {"matched_qpn", jsonInt(m.matched_qpn)},
                {"receive_key", key_json(m.receive_key)},
                {"send_key", key_json(m.send_key)},
            }));
        }

        return jsonObject({
            {"authority", jsonString("SimllmNativeRnicSession")},
            {"hardware_config_sha256", jsonOptString(hardware_config_sha256)},
            {"hardware_mode", jsonString("structural")},
            {"rx_matches", jsonArray(match_jsons)},
            {"schema", jsonString(kRnicBookkeepingProjectionV2Schema)},
            {"session_id", jsonString(session_id)},
            {"wqes", jsonArray(wqe_jsons)},
        });
    }

private:
    CqObject& requireCq(std::uint32_t endpoint, std::uint64_t cq_id) {
        const auto it = cqs_.find({endpoint, cq_id});
        if (it == cqs_.end()) {
            throw std::out_of_range("unknown RDMA standalone CQ");
        }
        return it->second;
    }

    const CqObject& requireCq(
        std::uint32_t endpoint,
        std::uint64_t cq_id) const {
        const auto it = cqs_.find({endpoint, cq_id});
        if (it == cqs_.end()) {
            throw std::out_of_range("unknown RDMA standalone CQ");
        }
        return it->second;
    }

    SqObject& requireSq(std::uint32_t endpoint, std::uint64_t sq_id) {
        const auto it = sqs_.find({endpoint, sq_id});
        if (it == sqs_.end()) {
            throw std::out_of_range("unknown RDMA SQ");
        }
        return it->second;
    }

    const SqObject& requireSq(
        std::uint32_t endpoint,
        std::uint64_t sq_id) const {
        const auto it = sqs_.find({endpoint, sq_id});
        if (it == sqs_.end()) {
            throw std::out_of_range("unknown RDMA SQ");
        }
        return it->second;
    }

    RqObject& requireRq(std::uint32_t endpoint, std::uint64_t rq_id) {
        const auto it = rqs_.find({endpoint, rq_id});
        if (it == rqs_.end()) {
            throw std::out_of_range("unknown RDMA RQ");
        }
        return it->second;
    }

    const RqObject& requireRq(
        std::uint32_t endpoint,
        std::uint64_t rq_id) const {
        const auto it = rqs_.find({endpoint, rq_id});
        if (it == rqs_.end()) {
            throw std::out_of_range("unknown RDMA RQ");
        }
        return it->second;
    }

    SrqObject& requireSrq(std::uint32_t endpoint, std::uint64_t srq_id) {
        const auto it = srqs_.find({endpoint, srq_id});
        if (it == srqs_.end()) {
            throw std::out_of_range("unknown RDMA SRQ");
        }
        return it->second;
    }

    const SrqObject& requireSrq(
        std::uint32_t endpoint,
        std::uint64_t srq_id) const {
        const auto it = srqs_.find({endpoint, srq_id});
        if (it == srqs_.end()) {
            throw std::out_of_range("unknown RDMA SRQ");
        }
        return it->second;
    }

    const RdmaWqeRecord& wqe(WqeId gid) const {
        if (gid == 0 || gid > wqes_.size()) {
            throw std::out_of_range("unknown global RDMA WQE ID");
        }
        return wqes_[static_cast<std::size_t>(gid - 1)];
    }

    RdmaWqeRecord& mutableWqe(WqeId gid) {
        return const_cast<RdmaWqeRecord&>(wqe(gid));
    }

    std::map<QueuePairId, CqObject> cqs_;
    std::map<QueuePairId, SqObject> sqs_;
    std::map<QueuePairId, RqObject> rqs_;
    std::map<QueuePairId, SrqObject> srqs_;
    std::map<EndpointQpn, ResponderTarget> responder_qps_;

    std::vector<RdmaWqeRecord> wqes_;
    std::map<RdmaWqeKey, std::size_t> wqe_index_by_key_;
    std::vector<RdmaRxMatchRecord> rx_matches_;
    std::vector<RdmaCqNotificationEvent> cq_notifications_;
    std::vector<RdmaSrqLimitEvent> srq_limit_events_;
    std::vector<RdmaEvidenceEvent> evidence_;

    WqeId next_global_wqe_id_{1};
    std::uint64_t next_notification_seq_{0};
    Picoseconds last_time_ps_{0};
    bool fatal_{false};
};

RdmaWorkQueueSession::RdmaWorkQueueSession()
    : impl_(std::make_unique<Impl>()) {}

RdmaWorkQueueSession::~RdmaWorkQueueSession() = default;

void RdmaWorkQueueSession::registerCq(const RdmaCqConfig& config) {
    impl_->registerCq(config);
}

void RdmaWorkQueueSession::registerSq(const RdmaSqConfig& config) {
    impl_->registerSq(config);
}

void RdmaWorkQueueSession::registerRq(const RdmaRqConfig& config) {
    impl_->registerRq(config);
}

void RdmaWorkQueueSession::registerSrq(const RdmaSrqConfig& config) {
    impl_->registerSrq(config);
}

void RdmaWorkQueueSession::attachResponderQpToSrq(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    std::uint64_t srq_id) {
    impl_->attachResponderQpToSrq(endpoint, qpn, srq_id);
}

void RdmaWorkQueueSession::rearmSrqLimit(
    std::uint32_t endpoint,
    std::uint64_t srq_id,
    std::size_t lwm_limit) {
    impl_->rearmSrqLimit(endpoint, srq_id, lwm_limit);
}

RdmaPostResult RdmaWorkQueueSession::postSend(
    std::uint32_t endpoint,
    std::uint64_t sq_id,
    const RdmaSendWr& wr,
    Picoseconds now_ps) {
    return impl_->postSend(endpoint, sq_id, wr, now_ps);
}

RdmaPostChainResult RdmaWorkQueueSession::postSendChain(
    std::uint32_t endpoint,
    std::uint64_t sq_id,
    const std::vector<RdmaSendWr>& chain,
    Picoseconds now_ps) {
    return impl_->postSendChain(endpoint, sq_id, chain, now_ps);
}

RdmaPostResult RdmaWorkQueueSession::postRecv(
    std::uint32_t endpoint,
    std::uint64_t rq_id,
    const RdmaRecvWr& wr,
    Picoseconds now_ps) {
    return impl_->postRecv(endpoint, rq_id, wr, now_ps);
}

RdmaPostChainResult RdmaWorkQueueSession::postRecvChain(
    std::uint32_t endpoint,
    std::uint64_t rq_id,
    const std::vector<RdmaRecvWr>& chain,
    Picoseconds now_ps) {
    return impl_->postRecvChain(endpoint, rq_id, chain, now_ps);
}

RdmaPostResult RdmaWorkQueueSession::postSrqRecv(
    std::uint32_t endpoint,
    std::uint64_t srq_id,
    const RdmaRecvWr& wr,
    Picoseconds now_ps) {
    return impl_->postSrqRecv(endpoint, srq_id, wr, now_ps);
}

RdmaPostChainResult RdmaWorkQueueSession::postSrqRecvChain(
    std::uint32_t endpoint,
    std::uint64_t srq_id,
    const std::vector<RdmaRecvWr>& chain,
    Picoseconds now_ps) {
    return impl_->postSrqRecvChain(endpoint, srq_id, chain, now_ps);
}

RdmaDoorbellResult RdmaWorkQueueSession::ringDoorbell(
    std::uint32_t endpoint,
    std::uint64_t sq_id,
    Picoseconds now_ps) {
    return impl_->ringDoorbell(endpoint, sq_id, now_ps);
}

void RdmaWorkQueueSession::onNetworkEvent(
    std::uint32_t endpoint,
    std::uint64_t sq_id,
    const NetworkEvent& event) {
    impl_->onNetworkEvent(endpoint, sq_id, event);
}

void RdmaWorkQueueSession::armCq(
    std::uint32_t endpoint,
    std::uint64_t cq_id,
    bool solicited_only,
    Picoseconds now_ps) {
    impl_->armCq(endpoint, cq_id, solicited_only, now_ps);
}

std::vector<RdmaNormalizedCqe> RdmaWorkQueueSession::pollCq(
    std::uint32_t endpoint,
    std::uint64_t cq_id,
    std::size_t max_entries,
    Picoseconds now_ps) {
    return impl_->pollCq(endpoint, cq_id, max_entries, now_ps);
}

std::size_t RdmaWorkQueueSession::drainUnsignaledTail(
    std::uint32_t endpoint,
    std::uint64_t sq_id,
    Picoseconds now_ps) {
    return impl_->drainUnsignaledTail(endpoint, sq_id, now_ps);
}

std::size_t RdmaWorkQueueSession::teardownSq(
    std::uint32_t endpoint,
    std::uint64_t sq_id,
    Picoseconds now_ps) {
    return impl_->teardownSq(endpoint, sq_id, now_ps);
}

void RdmaWorkQueueSession::teardownRq(
    std::uint32_t endpoint,
    std::uint64_t rq_id,
    Picoseconds now_ps) {
    impl_->teardownRq(endpoint, rq_id, now_ps);
}

void RdmaWorkQueueSession::teardownSrq(
    std::uint32_t endpoint,
    std::uint64_t srq_id,
    Picoseconds now_ps) {
    impl_->teardownSrq(endpoint, srq_id, now_ps);
}

std::size_t RdmaWorkQueueSession::progress(Picoseconds now_ps) {
    return impl_->progress(now_ps);
}

std::optional<Picoseconds> RdmaWorkQueueSession::nextEventTime() const {
    return impl_->nextEventTime();
}

bool RdmaWorkQueueSession::hasPendingPhysicalWork() const noexcept {
    return impl_->hasPendingPhysicalWork();
}

bool RdmaWorkQueueSession::quiescent() const noexcept {
    return impl_->quiescent();
}

bool RdmaWorkQueueSession::fatal() const noexcept {
    return impl_->fatal();
}

RdmaCqRuntimeStats RdmaWorkQueueSession::cqStats(
    std::uint32_t endpoint,
    std::uint64_t cq_id) const {
    return impl_->cqStats(endpoint, cq_id);
}

RdmaSqRuntimeStats RdmaWorkQueueSession::sqStats(
    std::uint32_t endpoint,
    std::uint64_t sq_id) const {
    return impl_->sqStats(endpoint, sq_id);
}

RdmaReceiveQueueRuntimeStats RdmaWorkQueueSession::rqStats(
    std::uint32_t endpoint,
    std::uint64_t rq_id) const {
    return impl_->rqStats(endpoint, rq_id);
}

RdmaReceiveQueueRuntimeStats RdmaWorkQueueSession::srqStats(
    std::uint32_t endpoint,
    std::uint64_t srq_id) const {
    return impl_->srqStats(endpoint, srq_id);
}

const std::vector<RdmaWqeRecord>&
RdmaWorkQueueSession::wqeRecords() const noexcept {
    return impl_->wqeRecords();
}

const RdmaWqeRecord& RdmaWorkQueueSession::wqeByKey(
    const RdmaWqeKey& key) const {
    return impl_->wqeByKey(key);
}

const std::vector<RdmaRxMatchRecord>&
RdmaWorkQueueSession::rxMatches() const noexcept {
    return impl_->rxMatches();
}

const std::vector<RdmaCqNotificationEvent>&
RdmaWorkQueueSession::cqNotifications() const noexcept {
    return impl_->cqNotifications();
}

const std::vector<RdmaSrqLimitEvent>&
RdmaWorkQueueSession::srqLimitEvents() const noexcept {
    return impl_->srqLimitEvents();
}

const std::vector<RdmaEvidenceEvent>&
RdmaWorkQueueSession::evidence() const noexcept {
    return impl_->evidence();
}

void RdmaWorkQueueSession::validateInvariants() const {
    impl_->validateInvariants();
}

std::string RdmaWorkQueueSession::renderBookkeepingV2Json(
    const std::string& session_id,
    const std::optional<std::string>& hardware_config_sha256) const {
    return impl_->renderBookkeepingV2Json(session_id, hardware_config_sha256);
}

}  // namespace simllm::rnic
