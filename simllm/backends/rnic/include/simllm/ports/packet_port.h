#ifndef SIMLLM_PORTS_PACKET_PORT_H
#define SIMLLM_PORTS_PACKET_PORT_H

#include <cstdint>

// Canonical C++ type identities retain their historical namespace so compiled
// wire clients keep the same ABI. New producers use the neutral aliases below.
// The records contain no queue ownership or RNIC lifecycle implementation.
namespace simllm::rnic {

using Picoseconds = std::uint64_t;
using WqeId = std::uint64_t;
using FlowId = std::uint64_t;
using PolicyContextToken = std::uint64_t;
using NetworkToken = std::uint64_t;

inline constexpr std::uint32_t kNetworkPortAbiVersionV1 = 1;
inline constexpr std::uint32_t kNetworkPortAbiVersionV2 = 2;
// ABI v1 remains the source-compatible default. A v2 port advertises its
// capabilities before the first descriptor is constructed.
inline constexpr std::uint32_t kNetworkPortAbiVersion =
    kNetworkPortAbiVersionV1;

enum class NetworkSubmitStatus {
    Accepted,
    Busy,
    Rejected,
};

enum class NetworkEventKind {
    // Transport retirement, which may follow destination visibility.
    Delivered,
    Dropped,
    // The session declares producer issue versus physical link grant.
    PacketTxStarted,
    PacketTxFinished,
    PacketRxArrived,
    EcnMarked,
    CnpReceived,
    EligibilityUpdated,
    RateUpdated,
    PfcFrameSubmitted,
    PfcPaused,
    PfcResumed,
    LinkStateChanged,
};

enum class NetworkEventScope {
    FlowExtent,
    PacketAttempt,
    TransportControl,
};

enum class NetworkPacketKind {
    Data,
    Retransmission,
    Ack,
    Nak,
    Cnp,
    Pfc,
    OtherControl,
};

enum class DropEvidenceProvenance {
    None,
    Controlled,
    Asserted,
    Observed,
    Inferred,
};

enum class NetworkLinkState {
    Unknown,
    Up,
    Down,
};

enum class DropLocation {
    None,
    TxPort,
    Fabric,
    RxPort,
};

enum class DropReason {
    None,
    Injected,
    QueueOverflow,
    LinkDown,
    PolicyRejected,
};

// Version 1 carries one admitted WQE extent. Packetization may emit several
// extents later without exposing SQ, CQ, QP or QPC objects to the network.
struct NetworkTxDescriptor {
    std::uint32_t abi_version{kNetworkPortAbiVersion};
    // Correlation IDs are opaque to NetworkPort implementations. They do not
    // grant ownership of the corresponding producer or application objects.
    // Legacy wqe_id and qpn names are opaque for a peer producer; no RNIC
    // queue is created or implied by populating these correlation fields.
    WqeId wqe_id{0};
    std::uint64_t wr_id{0};
    FlowId flow_id{0};
    std::uint32_t flow_tag{0};
    PolicyContextToken policy_context_token{0};
    std::uint32_t source{0};
    std::uint32_t destination{0};
    std::uint32_t qpn{0};
    std::uint8_t traffic_class{0};
    std::uint64_t payload_bytes{0};
    std::uint32_t extent_index{0};
    std::uint32_t extent_count{1};
    Picoseconds eligible_at_ps{0};
    // Set by a packetizing producer on ABI v2 so the wire can carry the
    // sequence number a responder checks and can tell a first transmission
    // from a replay. A v1 flow extent leaves both at zero.
    std::uint32_t psn{0};
    std::uint32_t transmission_attempt{0};
    // Optional RoCEv2 WQE metadata and packetizer-computed byte geometry.
    std::uint8_t roce_opcode{0};
    std::uint32_t sge_count{1};
    std::uint64_t payload_offset_bytes{0};
    std::uint64_t wire_bytes{0};
};

struct NetworkPortCapabilities {
    // One session uses exactly this producer version. A v2 consumer must
    // reject a v1 producer before setup or submission; there is no implicit
    // degradation. Compatibility requires an explicitly constructed v1
    // session.
    std::uint32_t abi_version{kNetworkPortAbiVersionV1};
    bool packet_attempt_events{false};
    bool ecn_cnp_events{false};
    bool policy_update_events{false};
    bool pfc_events{false};
    bool dynamic_link_events{false};
};

struct NetworkSubmitResult {
    NetworkSubmitStatus status{NetworkSubmitStatus::Rejected};
    NetworkToken token{0};
    bool has_retry_time{false};
    Picoseconds retry_at_ps{0};
    DropLocation rejection_location{DropLocation::TxPort};
    DropReason rejection_reason{DropReason::PolicyRejected};

    static NetworkSubmitResult accepted(NetworkToken accepted_token) {
        NetworkSubmitResult result;
        result.status = NetworkSubmitStatus::Accepted;
        result.token = accepted_token;
        result.rejection_location = DropLocation::None;
        result.rejection_reason = DropReason::None;
        return result;
    }

    static NetworkSubmitResult busy(Picoseconds retry_time_ps) {
        NetworkSubmitResult result;
        result.status = NetworkSubmitStatus::Busy;
        result.has_retry_time = true;
        result.retry_at_ps = retry_time_ps;
        result.rejection_location = DropLocation::None;
        result.rejection_reason = DropReason::None;
        return result;
    }

    static NetworkSubmitResult rejected(
        DropLocation location = DropLocation::TxPort,
        DropReason reason = DropReason::PolicyRejected) {
        NetworkSubmitResult result;
        result.status = NetworkSubmitStatus::Rejected;
        result.rejection_location = location;
        result.rejection_reason = reason;
        return result;
    }
};

struct NetworkEvent {
    std::uint32_t abi_version{kNetworkPortAbiVersion};
    NetworkEventKind kind{NetworkEventKind::Delivered};
    NetworkEventScope scope{NetworkEventScope::FlowExtent};
    // Flow-extent events use token directly. Packet-attempt events use a
    // separate session-unique token and retain the admitted extent token in
    // parent_token. Intermediate packet observations never consume a token.
    NetworkToken token{0};
    NetworkToken parent_token{0};
    WqeId wqe_id{0};
    Picoseconds event_time_ps{0};
    std::uint32_t extent_index{0};
    std::uint64_t packet_index{0};
    std::uint32_t transmission_attempt{0};
    std::uint64_t payload_offset_bytes{0};
    std::uint64_t payload_bytes{0};
    std::uint64_t wire_bytes{0};
    NetworkPacketKind packet_kind{NetworkPacketKind::Data};
    bool ecn_marked{false};
    DropLocation drop_location{DropLocation::None};
    DropReason drop_reason{DropReason::None};
    std::uint64_t drop_resource_id{0};
    DropEvidenceProvenance drop_evidence{
        DropEvidenceProvenance::None};

    // Transport-control payload. The event kind selects the applicable
    // subset, and disabled capabilities must leave every field at its default.
    // ECN and CNP may reference either a live attempt or its bounded completed
    // tombstone. The parent extent terminal ends that correlation lifetime.
    PolicyContextToken policy_context_token{0};
    std::uint32_t source{0};
    std::uint32_t destination{0};
    std::uint64_t link_id{0};
    std::uint8_t priority{0};
    std::uint32_t pause_quanta{0};
    bool has_pause_duration{false};
    Picoseconds pause_duration_ps{0};
    Picoseconds effective_at_ps{0};
    bool has_effective_rate{false};
    std::uint64_t effective_rate_bps{0};
    NetworkLinkState link_state{NetworkLinkState::Unknown};
};

class NetworkPort {
public:
    virtual ~NetworkPort() = default;

    virtual NetworkPortCapabilities capabilities() const noexcept {
        return {};
    }

    // Busy must carry a strictly future retry time. Accepted tokens must be
    // nonzero. ABI v1 tokens remain unique while live; ABI v2 extent and
    // packet-attempt tokens are unique for the session. A completion for
    // another token does not revoke an advertised retry time.
    virtual NetworkSubmitResult trySubmit(
        const NetworkTxDescriptor& descriptor,
        Picoseconds now_ps) = 0;
};

}  // namespace simllm::rnic

namespace simllm::ports {

using Picoseconds = rnic::Picoseconds;
using ProducerId = rnic::WqeId;
using FlowId = rnic::FlowId;
using PolicyContextToken = rnic::PolicyContextToken;
using PortToken = rnic::NetworkToken;
using PortSubmitStatus = rnic::NetworkSubmitStatus;
using PortEventKind = rnic::NetworkEventKind;
using PortEventScope = rnic::NetworkEventScope;
using PacketKind = rnic::NetworkPacketKind;
using DropEvidenceProvenance = rnic::DropEvidenceProvenance;
using PortLinkState = rnic::NetworkLinkState;
using DropLocation = rnic::DropLocation;
using DropReason = rnic::DropReason;
using PortTxDescriptor = rnic::NetworkTxDescriptor;
using PortCapabilities = rnic::NetworkPortCapabilities;
using PortSubmitResult = rnic::NetworkSubmitResult;
using PortEvent = rnic::NetworkEvent;
using PacketPort = rnic::NetworkPort;

inline constexpr std::uint32_t kPacketPortAbiVersionV1 =
    rnic::kNetworkPortAbiVersionV1;
inline constexpr std::uint32_t kPacketPortAbiVersionV2 =
    rnic::kNetworkPortAbiVersionV2;
inline constexpr std::uint32_t kPacketPortAbiVersion =
    rnic::kNetworkPortAbiVersion;

}  // namespace simllm::ports

#endif  // SIMLLM_PORTS_PACKET_PORT_H
