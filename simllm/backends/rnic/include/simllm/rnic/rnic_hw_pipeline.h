#ifndef SIMLLM_RNIC_RNIC_HW_PIPELINE_H
#define SIMLLM_RNIC_RNIC_HW_PIPELINE_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "simllm/rnic/network_port.h"
#include "simllm/rnic/rnic_cc.h"

namespace simllm::rnic {

inline constexpr std::uint32_t kRnicHwPipelineConfigVersion = 1;
inline constexpr std::uint16_t kPfcEthertype = 0x8808U;
inline constexpr std::uint16_t kPfcOpcode = 0x0101U;
inline constexpr std::uint32_t kPfcFrameWireBytes = 64U;
inline constexpr std::uint32_t kPsnMask24 = 0x00FFFFFFU;

enum class HwPipelineOpcode : std::uint8_t {
    Send = 0,
    RdmaWrite = 1,
    RdmaRead = 2,
    AtomicFetchAdd = 3,
};

enum class HwQpLifecycleState : std::uint8_t {
    Rts = 0,
    Err = 1,
};

enum class HwCqeStatus : std::uint8_t {
    Success = 0,
    TransportRetryExceeded = 1,
    RnrRetryExceeded = 2,
    FlushedErr = 3,
};

enum class FaultBoundary : std::uint8_t {
    None = 0,
    TxPipeline = 1,
    WireSwitch = 2,
    RxPipeline = 3,
};

enum class FaultInjectionMode : std::uint8_t {
    Disabled = 0,
    DeterministicIndices = 1,
    BernoulliPpm = 2,
    ContiguousBurst = 3,
    DeterministicFirstAttemptPsns = 4,
};

struct FaultInjectorConfig {
    FaultInjectionMode mode{FaultInjectionMode::Disabled};
    FaultBoundary boundary{FaultBoundary::WireSwitch};
    std::vector<std::uint64_t> packet_indices{};
    std::vector<std::uint32_t> first_attempt_psns{};
    std::uint64_t drop_ppm{0};
    std::uint64_t seed{0};
    std::uint64_t burst_start_index{0};
    std::uint64_t burst_length{0};
    std::string reason{"injected_fault"};
};

struct FaultRecord {
    Picoseconds timestamp_ps{0};
    std::uint32_t endpoint{0};
    std::uint32_t qpn{0};
    std::uint32_t psn{0};
    std::uint64_t boundary_packet_index{0};
    FaultBoundary boundary{FaultBoundary::None};
    std::string location{};
    std::string reason{};
    DropEvidenceProvenance evidence_class{DropEvidenceProvenance::None};
    std::string evidence_label{};
};

struct PfcFrameEnvelope {
    Picoseconds emitted_at_ps{0};
    Picoseconds delivered_at_ps{0};
    std::uint32_t src_endpoint{0};
    std::uint32_t dst_endpoint{0};
    std::uint16_t ethertype{kPfcEthertype};
    std::uint16_t opcode{kPfcOpcode};
    std::uint16_t class_enable_vec{0};
    std::array<std::uint16_t, 8> class_quanta{0, 0, 0, 0, 0, 0, 0, 0};
    std::uint32_t wire_frame_bytes{kPfcFrameWireBytes};
    bool is_refresh{false};
};

struct HwPfcPriorityConfig {
    bool enabled{false};
    std::uint8_t priority{0};
    std::uint64_t xoff_threshold_bytes{4096};
    std::uint64_t xon_threshold_bytes{2048};
    std::uint64_t headroom_bytes{2048};
    std::uint64_t drain_bps{100000000000ULL};
    std::uint16_t pause_quanta{10};
    std::uint16_t refresh_quanta{8};
};

struct HwEndpointConfig {
    std::uint32_t version{kRnicHwPipelineConfigVersion};
    std::uint32_t endpoint_id{0};
    std::uint64_t mac_wire_bps{400000000000ULL};
    std::uint64_t mtu_bytes{1024};
    std::uint64_t data_header_bytes{48};
    std::uint64_t control_frame_bytes{64};
    std::uint64_t atomic_req_bytes{76};
    std::uint64_t atomic_ack_bytes{72};
    Picoseconds wqe_decode_ps{40};
    Picoseconds context_lookup_ps{60};
    Picoseconds dma_ps_per_64b{10};
    Picoseconds cqe_prod_ps{30};
    bool pfc_enabled{false};
    std::uint64_t non_pfc_rx_buffer_bytes{0};
    std::uint64_t non_pfc_rx_drain_bps{0};
    std::vector<HwPfcPriorityConfig> pfc_priorities{};
    RnicCcNotificationConfig dcqcn_notification{};
};

struct HwQpConfig {
    std::uint32_t endpoint_id{0};
    std::uint32_t qpn{1};
    std::uint32_t peer_endpoint_id{1};
    std::uint32_t peer_qpn{1};
    std::uint8_t priority{0};
    std::uint32_t initial_psn{0};
    std::uint64_t wire_bps_per_qp{0};
    bool retry_enabled{false};
    Picoseconds rto_ps{0};
    std::uint32_t max_retry_cnt{3};
    Picoseconds rnr_backoff_ps{5000};
    std::uint32_t max_rnr_retry{3};
    std::uint32_t initial_rq_posted{0};
    RnicCcReactionConfig dcqcn_reaction{};
};

struct HwWorkRequest {
    std::uint64_t wr_id{0};
    std::uint32_t endpoint_id{0};
    std::uint32_t qpn{1};
    HwPipelineOpcode opcode{HwPipelineOpcode::Send};
    std::uint64_t payload_bytes{0};
    Picoseconds post_at_ps{0};
    bool signaled{true};
};

struct HwCqeRecord {
    std::uint64_t wr_id{0};
    std::uint32_t endpoint_id{0};
    std::uint32_t qpn{0};
    HwPipelineOpcode opcode{HwPipelineOpcode::Send};
    HwCqeStatus status{HwCqeStatus::Success};
    bool is_responder{false};
    std::uint64_t byte_len{0};
    Picoseconds visible_at_ps{0};
};

struct HwQpMetrics {
    HwQpLifecycleState state{HwQpLifecycleState::Rts};
    std::uint64_t packets_sent{0};
    std::uint64_t read_response_packets{0};
    std::uint64_t retransmitted_packets{0};
    std::uint64_t recovery_episodes{0};
    std::uint64_t naks_received{0};
    std::uint64_t rnr_naks{0};
    std::uint64_t timeouts{0};
    std::uint64_t rq_consumed{0};
    std::uint32_t rq_remaining{0};
    std::uint64_t requester_tx_dma_bytes{0};
    std::uint64_t responder_rx_dma_bytes{0};
    std::uint64_t total_wire_bytes{0};
    std::uint64_t cnp_cuts{0};
    std::uint64_t current_rate_bps{0};
    Picoseconds last_packet_rx_arrived_ps{0};
};

struct HwEndpointMetrics {
    std::uint64_t mac_packets_serialized{0};
    std::uint64_t mac_wire_bytes_serialized{0};
    Picoseconds last_mac_done_at_ps{0};
    std::vector<std::uint32_t> mac_grant_qpn_sequence{};
    std::uint64_t xoff_frames_emitted{0};
    std::uint64_t xoff_refreshes_emitted{0};
    std::uint64_t xon_frames_emitted{0};
    std::uint64_t headroom_drops{0};
    std::uint64_t rx_buffer_drops{0};
    std::uint64_t cnps_emitted{0};
    std::array<Picoseconds, 8> pfc_last_paused_at_ps{0, 0, 0, 0, 0, 0, 0, 0};
    std::array<Picoseconds, 8> pfc_paused_until_ps{0, 0, 0, 0, 0, 0, 0, 0};
};

std::string hwCqeStatusLabel(HwCqeStatus status);
std::string hwQpStateLabel(HwQpLifecycleState state);
std::string faultBoundaryLabel(FaultBoundary boundary);
std::string dropEvidenceLabel(DropEvidenceProvenance evidence);
Picoseconds pfcQuantaToDurationPs(std::uint16_t quanta, std::uint64_t wire_bps);
void validateFaultInjectorConfig(const FaultInjectorConfig& config);
void validateFaultRecord(const FaultRecord& record);
void validateHwPfcPriorityConfig(const HwPfcPriorityConfig& config);
void validateHwEndpointConfig(const HwEndpointConfig& config);
void validateHwQpConfig(const HwQpConfig& config);

class RnicHwTxRxSession final {
public:
    explicit RnicHwTxRxSession(Picoseconds default_wire_delay_ps = 500);
    ~RnicHwTxRxSession();

    RnicHwTxRxSession(const RnicHwTxRxSession&) = delete;
    RnicHwTxRxSession& operator=(const RnicHwTxRxSession&) = delete;

    void addEndpoint(const HwEndpointConfig& config);
    void setLinkWireDelay(
        std::uint32_t src_endpoint,
        std::uint32_t dst_endpoint,
        Picoseconds wire_delay_ps);
    void addQp(const HwQpConfig& config);
    void postReceive(
        std::uint32_t endpoint_id,
        std::uint32_t qpn,
        std::uint32_t count = 1,
        Picoseconds post_at_ps = 0);
    void configureFaultInjector(const FaultInjectorConfig& config);
    void submitWorkRequest(const HwWorkRequest& wr);

    void deliverPfcFrame(
        const PfcFrameEnvelope& frame,
        Picoseconds deliver_at_ps);
    void emitPfcPause(
        std::uint32_t src_endpoint,
        std::uint32_t dst_endpoint,
        std::uint8_t priority,
        std::uint16_t quanta,
        Picoseconds emit_at_ps);
    void deliverCnp(
        std::uint32_t endpoint_id,
        std::uint32_t qpn,
        Picoseconds deliver_at_ps);

    void runUntilQuiescent(Picoseconds max_time_ps = 1000000000000ULL);

    HwQpMetrics qpMetrics(
        std::uint32_t endpoint_id,
        std::uint32_t qpn) const;
    HwEndpointMetrics endpointMetrics(std::uint32_t endpoint_id) const;
    const std::vector<HwCqeRecord>& cqes() const noexcept;
    std::vector<HwCqeRecord> endpointCqes(
        std::uint32_t endpoint_id,
        bool responder_only = false,
        bool requester_only = false) const;
    const std::vector<FaultRecord>& faults() const noexcept;
    const std::vector<PfcFrameEnvelope>& pfcFrames() const noexcept;
    const std::vector<std::uint64_t>& droppedIndicesAt(
        FaultBoundary boundary) const;
    void validateInvariants() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace simllm::rnic

#endif  // SIMLLM_RNIC_RNIC_HW_PIPELINE_H
