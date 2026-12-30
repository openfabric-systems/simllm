#ifndef SIMLLM_RNIC_RNIC_SUBSYSTEM_BUS_H
#define SIMLLM_RNIC_RNIC_SUBSYSTEM_BUS_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "simllm/rnic/network_port.h"

namespace simllm::rnic {

inline constexpr std::uint32_t kRnicSubsystemBusConfigVersion = 1;
inline constexpr const char* kRnicSubsystemBusImplementation =
    "simllm-rnic-subsystem-bus-v1";
inline constexpr const char* kRnicBusEventSchema =
    "simllm-rnic-bus-event-v1";

enum class RnicSubsystemKind : std::uint8_t {
    QueueCore,
    PcieDma,
    QpcManagement,
    Cca,
    Custom,
};

enum class RnicBusApplicability : std::uint8_t {
    Applicable,
    NotApplicable,
};

enum class RnicBusVirtualChannel : std::uint8_t {
    Vc0Control,
    Vc1Context,
    Vc2Dma,
    Vc3Completion,
};

enum class RnicBusMessageClass : std::uint8_t {
    DoorbellControl,
    QpcContext,
    DmaTransaction,
    CcaPacketize,
    CcaFeedback,
    CompletionEvent,
};

enum class RnicBusEventPhase : std::uint8_t {
    SignalEmitted,
    SlotInvoked,
};

const char* toString(RnicSubsystemKind kind) noexcept;
const char* toString(RnicBusApplicability applicability) noexcept;
const char* toString(RnicBusVirtualChannel vc) noexcept;
const char* toString(RnicBusMessageClass message_class) noexcept;
const char* toString(RnicBusEventPhase phase) noexcept;

struct RnicSubsystemBusConfig {
    std::uint32_t version{kRnicSubsystemBusConfigVersion};
    bool enabled{true};
    bool record_events{true};
    std::uint32_t mesh_cols{2};
    std::uint32_t mesh_rows{2};
    std::uint64_t flit_bytes{32};
    // BACK-53 is contention-free with zero bus cost by construction. Any
    // nonzero timing or bandwidth surcharge is rejected at configuration time.
    Picoseconds arbitration_surcharge_ps{0};
    Picoseconds hop_latency_ps{0};
    std::uint64_t link_bandwidth_bps{0};
};

void validateRnicSubsystemBusConfig(const RnicSubsystemBusConfig& config);
std::uint64_t computeRnicBusFlitCount(
    std::uint64_t transfer_bytes,
    std::uint64_t flit_bytes);

struct RnicNocTileCoord {
    std::uint32_t x{0};
    std::uint32_t y{0};
};

RnicNocTileCoord canonicalRnicSubsystemTile(RnicSubsystemKind kind);

struct RnicNocLinkId {
    std::uint32_t from_x{0};
    std::uint32_t from_y{0};
    std::uint32_t to_x{0};
    std::uint32_t to_y{0};

    bool operator<(const RnicNocLinkId& other) const noexcept;
    bool operator==(const RnicNocLinkId& other) const noexcept;
};

struct RnicSubsystemEndpoint {
    RnicSubsystemKind kind{RnicSubsystemKind::Custom};
    std::string instance_id;
    std::uint32_t tile_x{0};
    std::uint32_t tile_y{0};

    std::string endpointId() const;
};

struct RnicDeviceBusEndpoints {
    std::string queue_core;
    std::string pcie_dma;
    std::string qpc_management;
    std::string cca;
};

struct RnicSignalDecl {
    std::string name;
    RnicBusMessageClass message_class{RnicBusMessageClass::DoorbellControl};
};

struct RnicSlotDecl {
    std::string name;
    RnicBusMessageClass message_class{RnicBusMessageClass::DoorbellControl};
};

struct RnicBusPayload {
    std::uint32_t qpn{0};
    WqeId wqe_id{0};
    std::uint64_t batch_id{0};
    std::uint64_t token{0};
    std::uint64_t transfer_bytes{0};
    std::string tag;
};

using RnicSlotCallback = std::function<void(const RnicBusPayload&)>;

struct RnicSignalSlotConnection {
    std::uint64_t connection_id{0};
    std::string source_endpoint_id;
    std::string signal_name;
    std::string target_endpoint_id;
    std::string slot_name;
    RnicBusMessageClass message_class{RnicBusMessageClass::DoorbellControl};
    RnicBusVirtualChannel vc{RnicBusVirtualChannel::Vc0Control};
    std::uint32_t hop_count{0};
    std::vector<RnicNocLinkId> route_links;
};

struct RnicBusEvent {
    std::uint64_t sequence{0};
    std::uint64_t emission_id{0};
    std::uint64_t crossing_id{0};
    std::size_t fanout_index{0};
    std::size_t fanout_count{0};
    RnicBusEventPhase phase{RnicBusEventPhase::SignalEmitted};
    RnicBusVirtualChannel vc{RnicBusVirtualChannel::Vc0Control};
    RnicBusMessageClass message_class{RnicBusMessageClass::DoorbellControl};
    std::string source_endpoint_id;
    std::string signal_name;
    std::string target_endpoint_id;
    std::string slot_name;
    std::uint32_t hop_count{0};
    std::vector<RnicNocLinkId> route_links;
    std::uint64_t transfer_bytes{0};
    std::uint64_t flit_count{0};
    Picoseconds emitted_at_ps{0};
    Picoseconds delivered_at_ps{0};
    Picoseconds arbitration_wait_ps{0};
    Picoseconds service_delay_ps{0};
    RnicBusPayload payload;
};

struct RnicBusVcSummary {
    RnicBusVirtualChannel vc{RnicBusVirtualChannel::Vc0Control};
    std::uint64_t crossings{0};
    std::uint64_t injected_bytes{0};
    std::uint64_t injected_flits{0};
    std::uint64_t link_flits{0};
};

struct RnicBusLinkSummary {
    RnicNocLinkId link;
    std::uint64_t traversals{0};
    std::uint64_t bytes{0};
    std::uint64_t flits{0};
};

struct RnicSubsystemBusCounters {
    std::uint64_t emissions{0};
    std::uint64_t crossings{0};
    std::uint64_t events_emitted{0};
    std::uint64_t injected_bytes{0};
    std::uint64_t injected_flits{0};
    std::uint64_t link_flits{0};
};

class RnicSubsystemBus {
public:
    explicit RnicSubsystemBus(RnicSubsystemBusConfig config = {});
    ~RnicSubsystemBus();

    RnicSubsystemBus(const RnicSubsystemBus&) = delete;
    RnicSubsystemBus& operator=(const RnicSubsystemBus&) = delete;
    RnicSubsystemBus(RnicSubsystemBus&&) = delete;
    RnicSubsystemBus& operator=(RnicSubsystemBus&&) = delete;

    void registerEndpoint(const RnicSubsystemEndpoint& endpoint);
    void declareSignal(
        const std::string& endpoint_id,
        const RnicSignalDecl& signal);
    void declareSlot(
        const std::string& endpoint_id,
        const RnicSlotDecl& slot,
        RnicSlotCallback callback = {});
    std::uint64_t connect(
        const std::string& source_endpoint_id,
        const std::string& signal_name,
        const std::string& target_endpoint_id,
        const std::string& slot_name,
        RnicBusVirtualChannel vc);
    void seal();

    // Schedules a crossing at an exact hardware stage timestamp >= last
    // flushed bus timestamp, firing in global (timestamp, schedule_sequence)
    // order when flushThrough() or emitSignal() advances to or past that time.
    void scheduleSignal(
        Picoseconds crossing_at_ps,
        const std::string& source_endpoint_id,
        const std::string& signal_name,
        const RnicBusPayload& payload);

    // Flushes any scheduled crossings up to `now_ps` and then immediately
    // delivers `signal_name` across all connected slots in registration order.
    std::size_t emitSignal(
        Picoseconds now_ps,
        const std::string& source_endpoint_id,
        const std::string& signal_name,
        const RnicBusPayload& payload);

    std::size_t flushThrough(Picoseconds now_ps);

    const RnicSubsystemBusConfig& config() const noexcept;
    RnicBusApplicability applicability() const noexcept;
    bool isSealed() const noexcept;
    std::size_t pendingScheduledCount() const noexcept;
    Picoseconds lastFlushedTimePs() const noexcept;

    std::vector<RnicSubsystemEndpoint> endpoints() const;
    const std::vector<RnicSignalSlotConnection>& connections() const noexcept;
    const std::vector<RnicBusEvent>& events() const noexcept;
    const RnicSubsystemBusCounters& counters() const noexcept;
    std::vector<RnicBusVcSummary> vcSummaries() const;
    std::vector<RnicBusLinkSummary> linkSummaries() const;

    void validateInvariants() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

std::string renderRnicBusEventsJson(const RnicSubsystemBus& bus);
std::string renderRnicBusSummaryJson(const RnicSubsystemBus& bus);

}  // namespace simllm::rnic

#endif  // SIMLLM_RNIC_RNIC_SUBSYSTEM_BUS_H
