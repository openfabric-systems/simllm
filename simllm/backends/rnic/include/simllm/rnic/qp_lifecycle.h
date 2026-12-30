#ifndef SIMLLM_RNIC_QP_LIFECYCLE_H
#define SIMLLM_RNIC_QP_LIFECYCLE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "simllm/rnic/host_memory.h"
#include "simllm/rnic/pcie_fabric.h"
#include "simllm/rnic/work_queue.h"

namespace simllm::rnic {

inline constexpr const char* kRnicQpLifecycleSchemaV1 =
    "simllm-rnic-qp-lifecycle-v1";
inline constexpr std::uint32_t kQpMaxPsnExclusive = (1U << 24);
inline constexpr std::uint8_t kQpMaxRetryCount = 7;

enum class QpState : std::uint8_t {
    Reset,
    Init,
    Rtr,
    Rts,
    Sqd,
    Sqe,
    Err,
    TornDown,
};

enum class QpSqdSubstate : std::uint8_t {
    NotApplicable,
    Draining,
    Drained,
};

enum class QpTransportFamily : std::uint8_t {
    RoceV2,
    InfiniBand,
    Iwarp,
};

enum class QpDataTransportKind : std::uint8_t {
    RdmaNativeWire,
    IwarpTcpStream,
};

enum class QpPairingMechanism : std::uint8_t {
    ManualOobTcp,
    RdmaCm,
    IbCm,
};

enum class QpPairingStatus : std::uint8_t {
    Established,
    Rejected,
    TimedOut,
};

enum class QpFirmwareCommandKind : std::uint8_t {
    Rst2Init,
    Init2Rtr,
    Rtr2Rts,
    Rts2Sqd,
    Sqd2Rts,
    Sqe2Rts,
    ToErr,
    ToRst,
    DestroyQp,
};

enum class QpControlEventKind : std::uint8_t {
    FirmwareCommand,
    TcpSyn,
    TcpSynAck,
    TcpAck,
    TcpConnected,
    TcpAttrExchange,
    AddrResolved,
    RouteResolved,
    CmReq,
    CmRep,
    CmRtu,
    CmRej,
    CmTimeout,
    Established,
};

enum class QpContextTier : std::uint8_t {
    OnDieSram,
    DeviceMemory,
    HostPinnedMemory,
};

inline constexpr std::uint32_t kQpAccessLocalWrite = 1U << 0;
inline constexpr std::uint32_t kQpAccessRemoteRead = 1U << 1;
inline constexpr std::uint32_t kQpAccessRemoteWrite = 1U << 2;
inline constexpr std::uint32_t kQpAccessRemoteAtomic = 1U << 3;

const char* toString(QpState state) noexcept;
const char* toString(QpSqdSubstate substate) noexcept;
const char* toString(QpTransportFamily family) noexcept;
const char* toString(QpDataTransportKind kind) noexcept;
const char* toString(QpPairingMechanism mechanism) noexcept;
const char* toString(QpPairingStatus status) noexcept;
const char* toString(QpFirmwareCommandKind kind) noexcept;
const char* toString(QpControlEventKind kind) noexcept;
const char* toString(QpContextTier tier) noexcept;

struct QpPolicyContext {
    std::string policy_kind{"dcqcn"};
    PolicyContextToken policy_context_token{1};
};

struct QpContextPlacementConfig {
    std::size_t qpc_sram_entries{64};
    std::size_t wqe_sram_entries{64};
    std::size_t mpt_mtt_sram_entries{64};
    Picoseconds sram_hit_ps{20};
    // ConnectX-7 default: internal context cache + host ICM over PCIe, with the
    // optional middle device-memory tier disabled unless explicitly enabled.
    bool device_memory_enabled{false};
    std::size_t qpc_device_memory_entries{0};
    Picoseconds device_memory_hit_ps{120};
};

struct QpEndpointConfig {
    std::uint32_t endpoint{0};
    HostMemoryDeviceOwnerId device_owner_id{1};
    QpTransportFamily transport_family{QpTransportFamily::RoceV2};
    std::optional<QpDataTransportKind> explicit_data_transport;
    std::string gid{"fe80::1"};
    std::uint16_t lid{1};
    std::uint32_t max_path_mtu_bytes{4096};
    std::uint32_t host_memory_path_id{2};
    std::uint64_t pcie_ordering_domain{1};
    Picoseconds fw_cmd_service_ps{2000};
    QpContextPlacementConfig placement{};
};

struct QpMemoryRegionConfig {
    std::uint32_t endpoint{0};
    std::uint64_t pd_id{1};
    std::uint64_t mr_id{1};
    HostMemoryMkey mkey{0x1001};
    std::uint32_t access_flags{
        kQpAccessLocalWrite | kQpAccessRemoteRead | kQpAccessRemoteWrite};
    std::uint64_t virtual_address{UINT64_C(0x100000000)};
    std::uint64_t length_bytes{4096};
    std::uint64_t page_size_bytes{4096};
};

struct QpCreateConfig {
    std::uint32_t endpoint{0};
    std::uint64_t pd_id{1};
    std::uint32_t qpn{101};
    std::uint64_t send_cq_id{1};
    std::uint64_t recv_cq_id{1};
    std::size_t sq_depth{16};
    std::size_t rq_depth{16};
    std::uint64_t page_size_bytes{4096};
    QpContextTier preferred_home_tier{QpContextTier::HostPinnedMemory};
    QpPolicyContext policy{};
};

struct QpInitAttr {
    std::uint16_t pkey_index{0};
    std::uint8_t port_num{1};
    std::uint32_t access_flags{
        kQpAccessLocalWrite | kQpAccessRemoteRead | kQpAccessRemoteWrite};
};

struct QpRtrAttr {
    std::uint32_t dest_qpn{0};
    std::uint32_t rq_psn{0};
    std::string peer_gid{"fe80::2"};
    std::uint16_t peer_lid{2};
    std::uint32_t path_mtu_bytes{4096};
    std::uint8_t min_rnr_timer{12};
    std::uint8_t max_dest_rd_atomic{4};
};

struct QpRtsAttr {
    std::uint32_t sq_psn{0};
    std::uint8_t timeout{14};
    std::uint8_t retry_cnt{7};
    std::uint8_t rnr_retry{7};
    std::uint8_t max_rd_atomic{4};
};

struct QpPairingRequest {
    QpPairingMechanism mechanism{QpPairingMechanism::ManualOobTcp};
    std::uint32_t initiator_endpoint{0};
    std::uint32_t initiator_qpn{101};
    std::uint32_t initiator_sq_psn{1000};
    std::uint32_t responder_endpoint{1};
    std::uint32_t responder_qpn{202};
    std::uint32_t responder_sq_psn{2000};
    std::uint32_t proposed_path_mtu_bytes{4096};
    std::uint8_t retry_cnt{7};
    std::uint8_t rnr_retry{6};
    std::uint8_t timeout{14};
    Picoseconds start_at_ps{0};
    Picoseconds control_one_way_ps{5000};
    Picoseconds tcp_attr_serialize_ps{1000};
    Picoseconds cm_retry_timeout_ps{20000};
    std::uint32_t max_cm_retries{3};
    bool responder_unresponsive{false};
};

struct QpControlPathEvent {
    std::uint64_t sequence{0};
    QpControlEventKind kind{QpControlEventKind::FirmwareCommand};
    std::optional<QpFirmwareCommandKind> fw_command;
    std::uint32_t source_endpoint{0};
    std::uint32_t destination_endpoint{0};
    std::uint32_t qpn{0};
    Picoseconds started_at_ps{0};
    Picoseconds completed_at_ps{0};
    std::string detail;
};

struct QpPairingOutcome {
    QpPairingStatus status{QpPairingStatus::Established};
    QpPairingMechanism mechanism{QpPairingMechanism::ManualOobTcp};
    QpTransportFamily transport_family{QpTransportFamily::RoceV2};
    QpDataTransportKind data_transport{QpDataTransportKind::RdmaNativeWire};
    bool tcp_carries_data_plane{false};
    std::optional<Picoseconds> tcp_connected_at_ps;
    std::optional<Picoseconds> attr_exchanged_at_ps;
    std::optional<Picoseconds> initiator_rts_at_ps;
    std::optional<Picoseconds> responder_rts_at_ps;
    std::optional<Picoseconds> both_rts_at_ps;
    Picoseconds terminal_at_ps{0};
    std::uint32_t attempts_sent{1};
    std::string failure_reason;
    std::vector<std::string> cm_event_sequence;
    std::size_t control_event_count{0};
};

struct QpCacheDomainStats {
    std::uint64_t sram_hits{0};
    std::uint64_t device_memory_hits{0};
    std::uint64_t host_pinned_misses{0};
    std::uint64_t sram_evictions{0};
    std::uint64_t device_memory_evictions{0};
    std::uint64_t pcie_icm_or_metadata_reads{0};
};

struct QpContextAccessResult {
    QpContextTier served_tier{QpContextTier::OnDieSram};
    Picoseconds started_at_ps{0};
    Picoseconds completed_at_ps{0};
    Picoseconds latency_ps{0};
    std::vector<HostMemoryTranslationStage> translation_stages;
    std::uint64_t metadata_pcie_reads{0};
    std::uint64_t access_pcie_reads{0};
};

struct QpRuntimeSnapshot {
    std::uint32_t endpoint{0};
    std::uint64_t pd_id{0};
    std::uint32_t qpn{0};
    QpState state{QpState::Reset};
    QpSqdSubstate sqd_substate{QpSqdSubstate::NotApplicable};
    QpTransportFamily transport_family{QpTransportFamily::RoceV2};
    QpDataTransportKind data_transport{QpDataTransportKind::RdmaNativeWire};
    bool tcp_carries_data_plane{false};
    bool recv_posting_allowed{false};
    bool send_posting_allowed{false};
    std::size_t inflight_sq_wqes{0};
    std::size_t posted_wqes_pending_flush{0};
    std::size_t flush_error_count{0};
    std::optional<std::uint32_t> dest_qpn;
    std::optional<std::uint32_t> sq_psn;
    std::optional<std::uint32_t> rq_psn;
    std::optional<std::uint32_t> path_mtu_bytes;
    std::optional<std::uint8_t> retry_cnt;
    std::optional<std::uint8_t> rnr_retry;
    HostMemoryAllocationId qpc_allocation_id{0};
    HostMemoryAllocationId sq_ring_allocation_id{0};
    HostMemoryAllocationId rq_ring_allocation_id{0};
    QpPolicyContext policy{};
    std::string hardware_qpc_sha256;
};

struct QpMigratedLedgerSummary {
    std::string session_id;
    std::uint32_t endpoint{0};
    std::uint64_t pd_id{0};
    std::uint32_t qpn{0};
    QpState qp_state{QpState::Rts};
    std::string policy_kind;
    PolicyContextToken policy_context_token{0};
    std::size_t migrated_wqe_count{0};
    std::string preserved_bookkeeping_v1_json;
    std::string lifecycle_record_json;
};

class QpLifecycleSession {
public:
    explicit QpLifecycleSession(
        std::shared_ptr<PcieFabric> shared_pcie_fabric = nullptr,
        std::shared_ptr<VirtualHostMemory> shared_host_memory = nullptr);
    ~QpLifecycleSession();

    QpLifecycleSession(const QpLifecycleSession&) = delete;
    QpLifecycleSession& operator=(const QpLifecycleSession&) = delete;

    void registerEndpoint(const QpEndpointConfig& config);
    void allocatePd(std::uint32_t endpoint, std::uint64_t pd_id);
    void deallocatePd(std::uint32_t endpoint, std::uint64_t pd_id);

    HostMemoryAllocationId registerMr(
        const QpMemoryRegionConfig& config,
        Picoseconds now_ps);
    void deregisterMr(
        std::uint32_t endpoint,
        std::uint64_t mr_id,
        Picoseconds now_ps);

    void createQp(const QpCreateConfig& config, Picoseconds now_ps);

    Picoseconds modifyQpToInit(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        const QpInitAttr& attr,
        Picoseconds now_ps);
    Picoseconds modifyQpToRtr(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        const QpRtrAttr& attr,
        Picoseconds now_ps);
    Picoseconds modifyQpToRts(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        const QpRtsAttr& attr,
        Picoseconds now_ps);
    Picoseconds modifyQpToSqd(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps);
    Picoseconds modifyQpSqdToRts(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps);
    void noteRecoverableSendFaultToSqe(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps);
    Picoseconds modifyQpSqeToRts(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps);
    Picoseconds modifyQpToErr(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps);
    Picoseconds modifyQpToReset(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps);
    Picoseconds teardownQp(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps);

    // Queue-state guards and drain hooks for lifecycle validation.
    void validatePostRecv(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::uint64_t mr_id,
        Picoseconds now_ps);
    void validatePostSend(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::uint64_t local_mr_id,
        std::optional<std::uint32_t> required_remote_access_flag,
        std::optional<std::pair<std::uint32_t, std::uint64_t>> remote_mr,
        Picoseconds now_ps);
    void retireInflightSend(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps);

    QpPairingOutcome pairEndpoints(const QpPairingRequest& request);

    // Context-hierarchy and translation locality probes backed by
    // VirtualHostMemory + PcieFabric.
    QpContextAccessResult accessQpc(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps);
    QpContextAccessResult accessSqWqeSlot(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::size_t slot_index,
        Picoseconds now_ps);
    QpContextAccessResult accessMrData(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::uint64_t mr_id,
        std::uint64_t offset_bytes,
        std::uint64_t payload_bytes,
        bool is_write,
        Picoseconds now_ps);

    QpMigratedLedgerSummary migrateCompatibilityLedger(
        const std::string& session_id,
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::size_t wqe_count,
        Picoseconds base_posted_at_ps);

    QpRuntimeSnapshot qpSnapshot(
        std::uint32_t endpoint,
        std::uint32_t qpn) const;
    QpCacheDomainStats qpcCacheStats(std::uint32_t endpoint) const;
    QpCacheDomainStats wqeCacheStats(std::uint32_t endpoint) const;
    QpCacheDomainStats mptMttCacheStats(std::uint32_t endpoint) const;

    std::size_t totalMptEntries(std::uint32_t endpoint) const;
    std::size_t totalMttEntries(std::uint32_t endpoint) const;
    const VirtualHostMemory& hostMemory() const noexcept;
    const PcieFabric& pcieFabric() const noexcept;
    const std::vector<QpControlPathEvent>& controlEvents() const noexcept;
    const std::vector<HostMemoryAccessRecord>& memoryAccesses() const noexcept;

    void validateInvariants() const;
    std::string renderSessionJson(const std::string& session_id) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace simllm::rnic

#endif  // SIMLLM_RNIC_QP_LIFECYCLE_H
