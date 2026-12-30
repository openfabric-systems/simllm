#ifndef SIMLLM_RNIC_RDMA_WORK_QUEUE_H
#define SIMLLM_RNIC_RDMA_WORK_QUEUE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "simllm/rnic/network_port.h"
#include "simllm/rnic/pcie_fabric.h"

namespace simllm::rnic {

inline constexpr std::uint32_t kRdmaWorkQueueRegistryVersion = 1;
inline constexpr std::uint64_t kRdmaWqebbBytes = 64;
inline constexpr std::uint64_t kRdmaMiniCqeBytes = 8;
inline constexpr const char* kRnicBookkeepingProjectionV2Schema =
    "simllm-rnic-bookkeeping-v2";

enum class RdmaWqKind : std::uint8_t {
    Send,
    Receive,
    SharedReceive,
};

enum class RdmaWqeOpcode : std::uint8_t {
    Send,
    SendWithImm,
    SendWithInv,
    RdmaWrite,
    RdmaWriteWithImm,
    RdmaRead,
    AtomicCmpAndSwp,
    AtomicFetchAndAdd,
    Recv,
};

enum class RdmaWqeState : std::uint8_t {
    Posted,
    Doorbelled,
    AwaitingFence,
    InFlight,
    AwaitingOrderedRetirement,
    RetiredUnsignaled,
    CompletionPending,
    CqeVisible,
    Reclaimed,
    Completed,
    Error,
};

enum class RdmaCompletionStatus : std::uint8_t {
    Success,
    TransportError,
    NetworkRejected,
    RnrRetryExceeded,
    LocalLengthError,
    FlushError,
};

enum class RdmaPostStatus : std::uint8_t {
    Accepted,
    SqFull,
    RqFull,
    SrqFull,
    Fatal,
};

enum class RdmaSqReclaimReason : std::uint8_t {
    SignaledCqPoll,
    LaterSignaledCqPoll,
    ModeledDrain,
    QpTeardown,
};

enum class RdmaCqeFormatProfile : std::uint8_t {
    Cqe64,
    Cqe128,
};

enum class RdmaCqeCompressionMode : std::uint8_t {
    Disabled,
    MiniCqeSameQueue,
};

enum class RdmaCqArmState : std::uint8_t {
    Disarmed,
    ArmedAny,
    ArmedSolicited,
};

enum class RdmaCqNotificationReason : std::uint8_t {
    ImmediateExistingCqe,
    CountThreshold,
    PeriodTimer,
};

enum class RdmaEvidenceKind : std::uint8_t {
    SqFull,
    RqFull,
    SrqFull,
    RnrExhausted,
    LocalLengthError,
    NetworkRejected,
    NetworkDrop,
    CqOverrun,
};

inline constexpr std::uint32_t kRdmaCqeValidWrId = 1U << 0;
inline constexpr std::uint32_t kRdmaCqeValidQpn = 1U << 1;
inline constexpr std::uint32_t kRdmaCqeValidSourceQpn = 1U << 2;
inline constexpr std::uint32_t kRdmaCqeValidOpcode = 1U << 3;
inline constexpr std::uint32_t kRdmaCqeValidStatus = 1U << 4;
inline constexpr std::uint32_t kRdmaCqeValidByteCount = 1U << 5;
inline constexpr std::uint32_t kRdmaCqeValidImmData = 1U << 6;
inline constexpr std::uint32_t kRdmaCqeValidInvRkey = 1U << 7;
inline constexpr std::uint32_t kRdmaCqeValidSyndrome = 1U << 8;
inline constexpr std::uint32_t kRdmaCqeValidVendorSyndrome = 1U << 9;

inline constexpr std::uint32_t kRdmaCqeFlagResponder = 1U << 0;
inline constexpr std::uint32_t kRdmaCqeFlagSolicited = 1U << 1;
inline constexpr std::uint32_t kRdmaCqeFlagCompressedMini = 1U << 2;

const char* toString(RdmaWqKind kind) noexcept;
const char* toString(RdmaWqeOpcode opcode) noexcept;
const char* toString(RdmaWqeState state) noexcept;
const char* toString(RdmaCompletionStatus status) noexcept;
const char* toString(RdmaPostStatus status) noexcept;
const char* toString(RdmaSqReclaimReason reason) noexcept;
const char* toString(RdmaCqNotificationReason reason) noexcept;

bool isOneSidedOpcode(RdmaWqeOpcode opcode) noexcept;
bool consumesResponderRecv(RdmaWqeOpcode opcode) noexcept;
std::uint64_t cqeStrideBytes(RdmaCqeFormatProfile profile);

struct RdmaWqebbEncoding {
    std::uint64_t control_bytes{16};
    std::uint64_t transport_bytes{0};
    std::uint64_t data_segment_bytes{0};
    std::uint64_t total_wqe_bytes{16};
    std::uint64_t wqebb_count{1};
    bool uses_inline_payload{false};
};

struct RdmaCqPcieBinding {
    PcieFabric* fabric{nullptr};
    std::uint32_t cq_memory_path_id{2};
    std::uint64_t completion_ordering_domain{2};
    std::uint32_t first_byte_offset{0};
    std::uint64_t client_id{1};
};

struct RdmaCqConfig {
    std::uint32_t endpoint{0};
    std::uint64_t cq_id{1};
    std::size_t cq_depth{64};
    RdmaCqeFormatProfile format_profile{RdmaCqeFormatProfile::Cqe64};
    RdmaCqeCompressionMode compression_mode{RdmaCqeCompressionMode::Disabled};
    std::size_t moderation_max_count{1};
    Picoseconds moderation_period_ps{0};
    Picoseconds cqe_write_service_ps{0};
    std::optional<RdmaCqPcieBinding> pcie_binding;
};

struct RdmaSqConfig {
    std::uint32_t endpoint{0};
    std::uint64_t sq_id{1};
    std::uint32_t qpn{1};
    std::uint64_t send_cq_id{1};
    PolicyContextToken policy_context_token{1};
    std::size_t sq_wr_depth{64};
    std::size_t sq_wqebb_capacity{128};
    std::uint64_t max_inline_bytes{256};
    Picoseconds doorbell_service_ps{0};
    Picoseconds wqe_fetch_per_wqebb_ps{0};
    Picoseconds qpc_lookup_service_ps{0};
    Picoseconds payload_dma_per_64b_ps{0};
    Picoseconds scheduler_service_ps{0};
    bool qpc_lookup_enabled{true};
    NetworkPort* network_port{nullptr};
};

struct RdmaRqConfig {
    std::uint32_t endpoint{0};
    std::uint64_t rq_id{1};
    std::uint32_t qpn{1};
    std::uint64_t recv_cq_id{1};
    std::size_t rq_depth{64};
    std::size_t max_sges{4};
};

struct RdmaSrqConfig {
    std::uint32_t endpoint{0};
    std::uint64_t srq_id{1};
    std::uint64_t recv_cq_id{1};
    std::size_t srq_depth{64};
    std::size_t max_sges{4};
    // Zero disables the low-watermark limit event; a positive value arms one
    // one-shot SrqLimitReached event when remaining posted receives <= limit.
    std::size_t lwm_limit{0};
};

struct RdmaSendWr {
    std::uint64_t wr_id{0};
    FlowId flow_id{0};
    std::uint32_t flow_tag{0};
    std::uint32_t destination_endpoint{0};
    std::uint32_t destination_qpn{0};
    std::uint64_t payload_bytes{0};
    std::size_t sge_count{1};
    RdmaWqeOpcode opcode{RdmaWqeOpcode::Send};
    bool signaled{true};
    bool inline_data{false};
    bool fence{false};
    bool solicited{false};
    std::uint32_t imm_data{0};
    std::uint32_t invalidated_rkey{0};
    std::uint8_t traffic_class{0};
    std::optional<Picoseconds> ibverbs_entry_at_ps;
    std::string transport_kind{"none"};
    std::uint64_t transport_object_id{0};
};

struct RdmaRecvWr {
    std::uint64_t wr_id{0};
    std::uint64_t buffer_bytes{0};
    std::size_t sge_count{1};
    std::optional<std::uint32_t> forbidden_prebound_qpn;
    std::string transport_kind{"none"};
    std::uint64_t transport_object_id{0};
    std::optional<Picoseconds> ibverbs_entry_at_ps;
};

RdmaWqebbEncoding computeSendWqebbEncoding(
    const RdmaSendWr& wr,
    std::uint64_t max_inline_bytes);

struct RdmaWqeKey {
    std::uint32_t endpoint{0};
    RdmaWqKind wq_kind{RdmaWqKind::Send};
    std::uint64_t wq_id{0};
    std::uint64_t post_sequence{0};

    bool operator==(const RdmaWqeKey& other) const noexcept;
    bool operator<(const RdmaWqeKey& other) const noexcept;
};

struct RdmaWqeTimeline {
    std::optional<Picoseconds> ibverbs_entry_at_ps;
    Picoseconds posted_at_ps{0};
    std::optional<Picoseconds> doorbelled_at_ps;
    std::optional<Picoseconds> doorbell_seen_at_ps;
    std::optional<Picoseconds> wqe_fetch_begin_at_ps;
    std::optional<Picoseconds> wqe_fetch_end_at_ps;
    std::optional<Picoseconds> qpc_ready_at_ps;
    std::optional<Picoseconds> payload_ready_at_ps;
    std::optional<Picoseconds> admitted_at_ps;
    std::optional<Picoseconds> network_accepted_at_ps;
    std::optional<Picoseconds> first_packet_at_ps;
    std::optional<Picoseconds> last_packet_at_ps;
    std::optional<Picoseconds> matched_at_ps;
    std::optional<Picoseconds> network_outcome_at_ps;
    std::optional<Picoseconds> transport_retired_at_ps;
    std::optional<Picoseconds> cqe_visible_at_ps;
    std::optional<Picoseconds> polled_at_ps;
    std::optional<Picoseconds> reclaimed_at_ps;

    // NIC start is strictly first_packet_at_ps (never ibv_post_send return).
    std::optional<Picoseconds> derivedStartLatencyPs() const;
};

struct RdmaWqeRecord {
    WqeId global_wqe_id{0};
    RdmaWqeKey key;
    std::uint64_t cq_id{0};
    std::optional<std::uint32_t> qpn;
    std::uint32_t destination_endpoint{0};
    std::uint32_t destination_qpn{0};
    std::uint64_t wr_id{0};
    FlowId flow_id{0};
    std::uint32_t flow_tag{0};
    RdmaWqeOpcode opcode{RdmaWqeOpcode::Send};
    bool signaled{true};
    bool inline_data{false};
    bool fence{false};
    bool solicited{false};
    std::uint64_t payload_bytes{0};
    std::uint32_t imm_data{0};
    std::uint32_t invalidated_rkey{0};
    std::size_t wr_ring_slot{0};
    std::vector<std::size_t> wqebb_slots;
    RdmaWqebbEncoding encoding;
    std::uint64_t doorbell_batch_id{0};
    std::string transport_kind{"none"};
    std::uint64_t transport_object_id{0};
    RdmaWqeTimeline timeline;
    RdmaWqeState state{RdmaWqeState::Posted};
    std::optional<NetworkToken> network_token;
    std::optional<RdmaCompletionStatus> completion_status;
    std::optional<std::uint64_t> cqe_sequence;
    std::optional<std::uint64_t> cq_producer_index;
    std::optional<std::uint64_t> cq_consume_sequence;
    std::optional<RdmaSqReclaimReason> sq_reclaim_reason;
    std::optional<std::uint64_t> reclaimed_by_post_sequence;
    std::optional<RdmaWqeKey> matched_peer_key;
    std::optional<std::uint32_t> matched_qpn;
    std::optional<std::uint64_t> matched_bytes;
};

struct RdmaRxMatchRecord {
    RdmaWqeKey send_key;
    RdmaWqeKey receive_key;
    Picoseconds matched_at_ps{0};
    std::uint32_t matched_qpn{0};
    std::uint64_t matched_bytes{0};
};

struct RdmaPostResult {
    RdmaPostStatus status{RdmaPostStatus::Fatal};
    WqeId global_wqe_id{0};
    RdmaWqeKey key;
    std::size_t wr_ring_slot{0};
    std::vector<std::size_t> wqebb_slots;
};

struct RdmaPostChainResult {
    RdmaPostStatus status{RdmaPostStatus::Accepted};
    std::vector<RdmaPostResult> accepted;
    std::optional<std::size_t> bad_wr_index;
};

struct RdmaDoorbellResult {
    std::uint64_t batch_id{0};
    std::size_t wqe_count{0};
    Picoseconds rung_at_ps{0};
    Picoseconds observed_at_ps{0};
};

struct RdmaNormalizedCqe {
    std::uint32_t endpoint{0};
    std::uint64_t cq_id{0};
    std::uint64_t cqe_sequence{0};
    std::uint64_t cq_producer_index{0};
    std::uint64_t cq_consume_sequence{0};
    std::size_t cq_slot{0};
    std::uint8_t owner_phase{0};
    WqeId global_wqe_id{0};
    RdmaWqeKey wqe_key;
    std::uint64_t wr_id{0};
    std::uint32_t qpn{0};
    std::uint32_t source_qpn{0};
    RdmaWqeOpcode opcode{RdmaWqeOpcode::Send};
    bool is_responder{false};
    RdmaCompletionStatus status{RdmaCompletionStatus::Success};
    std::uint32_t valid_fields{0};
    std::uint32_t flags{0};
    std::uint64_t byte_count{0};
    std::uint32_t imm_data{0};
    std::uint32_t invalidated_rkey{0};
    std::uint8_t syndrome{0};
    std::uint8_t vendor_syndrome{0};
    std::uint64_t physical_write_bytes{0};
    Picoseconds visible_at_ps{0};
    Picoseconds polled_at_ps{0};
};

struct RdmaCqNotificationEvent {
    std::uint32_t endpoint{0};
    std::uint64_t cq_id{0};
    std::uint64_t notification_sequence{0};
    RdmaCqNotificationReason reason{RdmaCqNotificationReason::CountThreshold};
    bool solicited_only{false};
    std::size_t qualifying_cqe_count{0};
    Picoseconds armed_at_ps{0};
    Picoseconds fired_at_ps{0};
};

struct RdmaSrqLimitEvent {
    std::uint32_t endpoint{0};
    std::uint64_t srq_id{0};
    std::size_t remaining_posted{0};
    std::size_t limit_threshold{0};
    Picoseconds observed_at_ps{0};
};

struct RdmaEvidenceEvent {
    RdmaEvidenceKind kind{RdmaEvidenceKind::SqFull};
    std::uint32_t endpoint{0};
    std::uint64_t queue_id{0};
    WqeId global_wqe_id{0};
    std::uint64_t wr_id{0};
    Picoseconds observed_at_ps{0};
};

struct RdmaCqRuntimeStats {
    std::uint32_t endpoint{0};
    std::uint64_t cq_id{0};
    std::size_t cq_depth{0};
    std::size_t unpolled_cqes{0};
    std::size_t high_watermark{0};
    std::uint64_t logical_cqes_visible{0};
    std::uint64_t logical_cqes_polled{0};
    std::uint64_t title_cqes_written{0};
    std::uint64_t mini_cqes_written{0};
    std::uint64_t physical_bytes_written{0};
    std::uint64_t notifications_emitted{0};
    std::uint64_t overruns{0};
    RdmaCqArmState arm_state{RdmaCqArmState::Disarmed};
};

struct RdmaSqRuntimeStats {
    std::uint32_t endpoint{0};
    std::uint64_t sq_id{0};
    std::size_t occupied_wr_entries{0};
    std::size_t occupied_wqebbs{0};
    std::size_t wr_high_watermark{0};
    std::size_t wqebb_high_watermark{0};
    std::uint64_t posted_wqes{0};
    std::uint64_t doorbells{0};
    std::uint64_t doorbelled_wqes{0};
    std::uint64_t reclaimed_wqes{0};
    std::uint64_t sq_full_rejections{0};
    bool torn_down{false};
};

struct RdmaReceiveQueueRuntimeStats {
    std::uint32_t endpoint{0};
    RdmaWqKind wq_kind{RdmaWqKind::Receive};
    std::uint64_t wq_id{0};
    std::size_t occupied_entries{0};
    std::size_t high_watermark{0};
    std::uint64_t posted_wqes{0};
    std::uint64_t matched_wqes{0};
    std::uint64_t reclaimed_wqes{0};
    std::uint64_t full_rejections{0};
    bool torn_down{false};
};

class RdmaWorkQueueSession {
public:
    RdmaWorkQueueSession();
    ~RdmaWorkQueueSession();

    RdmaWorkQueueSession(const RdmaWorkQueueSession&) = delete;
    RdmaWorkQueueSession& operator=(const RdmaWorkQueueSession&) = delete;

    void registerCq(const RdmaCqConfig& config);
    void registerSq(const RdmaSqConfig& config);
    void registerRq(const RdmaRqConfig& config);
    void registerSrq(const RdmaSrqConfig& config);
    void attachResponderQpToSrq(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::uint64_t srq_id);
    void rearmSrqLimit(
        std::uint32_t endpoint,
        std::uint64_t srq_id,
        std::size_t lwm_limit);

    RdmaPostResult postSend(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        const RdmaSendWr& wr,
        Picoseconds now_ps);
    RdmaPostChainResult postSendChain(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        const std::vector<RdmaSendWr>& chain,
        Picoseconds now_ps);

    RdmaPostResult postRecv(
        std::uint32_t endpoint,
        std::uint64_t rq_id,
        const RdmaRecvWr& wr,
        Picoseconds now_ps);
    RdmaPostChainResult postRecvChain(
        std::uint32_t endpoint,
        std::uint64_t rq_id,
        const std::vector<RdmaRecvWr>& chain,
        Picoseconds now_ps);

    RdmaPostResult postSrqRecv(
        std::uint32_t endpoint,
        std::uint64_t srq_id,
        const RdmaRecvWr& wr,
        Picoseconds now_ps);
    RdmaPostChainResult postSrqRecvChain(
        std::uint32_t endpoint,
        std::uint64_t srq_id,
        const std::vector<RdmaRecvWr>& chain,
        Picoseconds now_ps);

    RdmaDoorbellResult ringDoorbell(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        Picoseconds now_ps);

    void onNetworkEvent(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        const NetworkEvent& event);

    void armCq(
        std::uint32_t endpoint,
        std::uint64_t cq_id,
        bool solicited_only,
        Picoseconds now_ps);
    std::vector<RdmaNormalizedCqe> pollCq(
        std::uint32_t endpoint,
        std::uint64_t cq_id,
        std::size_t max_entries,
        Picoseconds now_ps);

    std::size_t drainUnsignaledTail(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        Picoseconds now_ps);
    std::size_t teardownSq(
        std::uint32_t endpoint,
        std::uint64_t sq_id,
        Picoseconds now_ps);
    void teardownRq(
        std::uint32_t endpoint,
        std::uint64_t rq_id,
        Picoseconds now_ps);
    void teardownSrq(
        std::uint32_t endpoint,
        std::uint64_t srq_id,
        Picoseconds now_ps);

    std::size_t progress(Picoseconds now_ps);
    std::optional<Picoseconds> nextEventTime() const;
    bool hasPendingPhysicalWork() const noexcept;
    bool quiescent() const noexcept;
    bool fatal() const noexcept;

    RdmaCqRuntimeStats cqStats(
        std::uint32_t endpoint,
        std::uint64_t cq_id) const;
    RdmaSqRuntimeStats sqStats(
        std::uint32_t endpoint,
        std::uint64_t sq_id) const;
    RdmaReceiveQueueRuntimeStats rqStats(
        std::uint32_t endpoint,
        std::uint64_t rq_id) const;
    RdmaReceiveQueueRuntimeStats srqStats(
        std::uint32_t endpoint,
        std::uint64_t srq_id) const;

    const std::vector<RdmaWqeRecord>& wqeRecords() const noexcept;
    const RdmaWqeRecord& wqeByKey(const RdmaWqeKey& key) const;
    const std::vector<RdmaRxMatchRecord>& rxMatches() const noexcept;
    const std::vector<RdmaCqNotificationEvent>& cqNotifications() const noexcept;
    const std::vector<RdmaSrqLimitEvent>& srqLimitEvents() const noexcept;
    const std::vector<RdmaEvidenceEvent>& evidence() const noexcept;

    void validateInvariants() const;
    std::string renderBookkeepingV2Json(
        const std::string& session_id,
        const std::optional<std::string>& hardware_config_sha256 =
            std::nullopt) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace simllm::rnic

#endif  // SIMLLM_RNIC_RDMA_WORK_QUEUE_H
