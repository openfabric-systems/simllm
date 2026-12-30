#ifndef SIMLLM_RNIC_PCIE_FABRIC_H
#define SIMLLM_RNIC_PCIE_FABRIC_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "simllm/rnic/network_port.h"

namespace simllm::rnic {

class GpuDevice;
class RnicDevice;

// Identity of one device attached to the fabric. Zero is the unattributed
// single-device identity every accepted BACK-10 artifact was produced with.
using PcieEndpointId = std::uint64_t;

// The fabric compares owner addresses and never dereferences them, so devices
// of different kinds share one claim table without the fabric depending on
// their headers.
using PcieEndpointOwnerToken = const void*;

enum class PcieDeviceKind : std::uint8_t {
    Host,
    Rnic,
    Gpu,
};

// An identity is attached while its device holds it and released after that
// device is destroyed. The fabric's charges are a monotone record of what
// crossed the link, so a released identity keeps its row and can never be
// claimed again: reassigning it would let one row mean two devices.
enum class PcieEndpointLifecycle : std::uint8_t {
    Attached,
    Released,
};

inline constexpr std::uint32_t kPcieFabricConfigVersion = 1;
inline constexpr std::uint32_t kPcieAnalyticalDelayProfileVersion = 1;
inline constexpr std::uint32_t kPcieTransactionAbiVersion = 1;
inline constexpr std::uint32_t kPcieTransactionResultVersion = 1;
inline constexpr std::uint32_t kPcieProbabilityScalePpm = 1'000'000;

enum class PcieServiceClass : std::uint8_t {
    UarDoorbell,
    BlueFlame,
    DoorbellRecord,
    WqeRead,
    QpcIcm,
    MttMpt,
    PayloadRead,
    PayloadWrite,
    CqeWrite,
    Command,
    Interrupt,
    OdpIommuFault,
    Count,
};

inline constexpr std::size_t kPcieServiceClassCount =
    static_cast<std::size_t>(PcieServiceClass::Count);

enum class PcieOperation : std::uint8_t {
    HostStore,
    PostedWrite,
    NonPostedRead,
};

enum class PcieDirection : std::uint8_t {
    HostToDevice,
    DeviceToHost,
    DeviceToDevice,
};

enum class PcieOrdering : std::uint8_t {
    // Preserve publication dependencies with separate posted-visibility and
    // non-posted-completion horizons. Posted traffic never inherits a prior
    // non-posted completion wait. This is not the complete PCIe RO, IDO, TC
    // or VC ordering matrix.
    VisibilityDependency,
    Independent,
};

enum class PcieGeneration : std::uint8_t {
    Gen1 = 1,
    Gen2 = 2,
    Gen3 = 3,
    Gen4 = 4,
    Gen5 = 5,
};

enum class PcieEndpointKind : std::uint8_t {
    MmioBar,
    HostPinnedMemory,
    GpuMemory,
    DeviceMemory,
};

struct PcieLatencyProfile {
    // V1 accepts exactly one fixed service-latency sample. Variable path
    // penalties use PcieAnalyticalDelayProfile below.
    std::vector<Picoseconds> samples_ps{0};
};

enum class PcieAnalyticalDelayKind : std::uint8_t {
    Disabled,
    Fixed,
    Gaussian,
    GaussianTailMixture,
};

struct PcieAnalyticalDelayProfile {
    std::uint32_t version{kPcieAnalyticalDelayProfileVersion};
    // Disabled is the only valid zero-incidence profile. Active kinds require
    // a nonzero incidence so configured delays cannot disappear silently.
    PcieAnalyticalDelayKind kind{PcieAnalyticalDelayKind::Disabled};
    // This is a statistical occurrence surrogate. It does not implement an
    // IOTLB, ATC, DDIO cache, NUMA route or GPU Direct state machine.
    std::uint32_t incidence_probability_ppm{0};
    Picoseconds mean_ps{0};
    Picoseconds standard_deviation_ps{0};
    std::uint32_t tail_probability_ppm{0};
    Picoseconds tail_mean_ps{0};
    Picoseconds tail_standard_deviation_ps{0};
};

struct PciePathPenaltyProfiles {
    // Each component is evaluated once per host store, posted-write fragment
    // or memory-read fragment. A read sample delays response availability,
    // not each Completion with Data packet.
    PcieAnalyticalDelayProfile numa;
    PcieAnalyticalDelayProfile iommu;
    PcieAnalyticalDelayProfile acs;
    PcieAnalyticalDelayProfile switch_path;
    PcieAnalyticalDelayProfile ddio_miss;
    PcieAnalyticalDelayProfile gpu_direct;
};

struct PciePathConfig {
    std::uint32_t path_id{0};
    PcieEndpointKind endpoint{PcieEndpointKind::HostPinnedMemory};
    bool enabled{true};
    Picoseconds base_latency_ps{0};
    PciePathPenaltyProfiles analytical_penalties;
};

struct PcieCreditConfig {
    std::uint32_t posted_header_credits{64};
    std::uint32_t posted_data_credits{4096};
    std::uint32_t nonposted_header_credits{64};
    // Memory Read requests carry no data and do not debit this standard pool.
    std::uint32_t nonposted_data_credits{1};
    std::uint32_t completion_header_credits{64};
    std::uint32_t completion_data_credits{4096};
};

struct PcieFabricConfig {
    std::uint32_t version{kPcieFabricConfigVersion};
    PcieGeneration generation{PcieGeneration::Gen5};
    std::uint16_t lane_count{16};
    std::uint32_t max_payload_size_bytes{256};
    std::uint32_t max_read_request_size_bytes{512};
    std::uint32_t read_completion_boundary_bytes{64};
    std::uint32_t posted_write_overhead_bytes{24};
    std::uint32_t read_request_overhead_bytes{24};
    std::uint32_t completion_overhead_bytes{20};
    std::uint32_t data_credit_unit_bytes{16};
    PcieCreditConfig host_to_device_credits;
    PcieCreditConfig device_to_host_credits;
    std::uint32_t max_outstanding_read_requests{64};
    std::uint64_t completion_buffer_bytes{64 * 1024};
    std::uint64_t max_tlps_per_transaction{1'000'000};
    Picoseconds credit_return_latency_ps{0};
    Picoseconds completion_buffer_release_latency_ps{0};
    // Counter-based analytical streams derive from this seed, path ID,
    // component ID and a transactional component-local draw index.
    std::uint64_t analytical_seed{0};
    // Identity of the fabric's host endpoint, which completes every access to
    // host-pinned memory and every translation-metadata read. Zero leaves host
    // completions unattributed and is the only value the accepted BACK-10,
    // BACK-19 and BACK-20 artifacts were produced with. A device may only
    // attach a fabric endpoint identity once this is nonzero.
    PcieEndpointId host_endpoint_id{0};
    PcieLatencyProfile host_store_latency_ps;
    PcieLatencyProfile posted_write_visibility_latency_ps;
    PcieLatencyProfile read_completion_latency_ps;
    std::vector<PciePathConfig> paths;
};

// Returns an explicit synthetic baseline, not an asserted ConnectX-7 profile.
// Path 1 is the MMIO BAR and path 2 is local pinned host memory.
PcieFabricConfig defaultPcieFabricConfig();

// Field-by-field comparison. Every device attaching to a shared fabric must
// agree with the fabric's own configuration, so this is the shared check
// rather than one copy per device kind.
bool samePcieFabricConfig(
    const PcieFabricConfig& lhs,
    const PcieFabricConfig& rhs);

struct PcieTransactionRequest {
    std::uint32_t abi_version{kPcieTransactionAbiVersion};
    std::uint32_t client_id{0};
    std::uint64_t client_token{0};
    PcieServiceClass service_class{PcieServiceClass::Count};
    PcieOperation operation{PcieOperation::PostedWrite};
    PcieDirection request_direction{PcieDirection::HostToDevice};
    PcieOrdering ordering{PcieOrdering::VisibilityDependency};
    std::uint32_t path_id{0};
    // Domain zero is a valid global dependency domain. Clients should use
    // nonzero namespaces when unrelated queues may share a fabric.
    std::uint64_t ordering_domain{0};
    std::uint64_t useful_bytes{0};
    std::uint64_t transfer_bytes{0};
    // Only low address bits are needed for DWORD, RCB and 4 KiB splitting.
    std::uint32_t first_byte_offset{0};
    Picoseconds submitted_at_ps{0};
};

// The two ends of one link traversal. Both zero is the unattributed shape and
// schedules exactly as it always did. Two rules keep the pair from naming a
// traversal that does not happen: a HostStore moves no link bytes in this
// model, so it carries no endpoint pair, and the two identities must differ,
// because an access inside one device's own memory never reaches the link.
struct PcieEndpointAttribution {
    PcieEndpointId requester_endpoint_id{0};
    PcieEndpointId completer_endpoint_id{0};
};

struct PcieDirectionAccounting {
    std::uint64_t tlps{0};
    std::uint64_t payload_bytes{0};
    std::uint64_t overhead_bytes{0};
    std::uint64_t modeled_link_bytes{0};
};

struct PcieWaitAccounting {
    Picoseconds ordering_ps{0};
    Picoseconds outstanding_read_ps{0};
    Picoseconds completion_buffer_ps{0};
    Picoseconds credit_ps{0};
    Picoseconds link_queue_ps{0};
};

struct PcieServiceDelayAccounting {
    Picoseconds host_store_ps{0};
    Picoseconds posted_write_visibility_ps{0};
    Picoseconds read_completion_ps{0};
};

struct PciePathDelayAccounting {
    Picoseconds base_ps{0};
    Picoseconds numa_ps{0};
    Picoseconds iommu_ps{0};
    Picoseconds acs_ps{0};
    Picoseconds switch_ps{0};
    Picoseconds ddio_miss_ps{0};
    Picoseconds gpu_direct_ps{0};
};

struct PcieAnalyticalDelayAccounting {
    std::uint64_t draws{0};
    std::uint64_t occurrences{0};
    std::uint64_t tail_draws{0};
};

struct PciePathProfileAccounting {
    PcieAnalyticalDelayAccounting numa;
    PcieAnalyticalDelayAccounting iommu;
    PcieAnalyticalDelayAccounting acs;
    PcieAnalyticalDelayAccounting switch_path;
    PcieAnalyticalDelayAccounting ddio_miss;
    PcieAnalyticalDelayAccounting gpu_direct;
};

struct PcieTransactionResult {
    std::uint32_t version{kPcieTransactionResultVersion};
    std::uint64_t transaction_id{0};
    std::uint32_t client_id{0};
    std::uint64_t client_token{0};
    PcieServiceClass service_class{PcieServiceClass::Count};
    PcieOperation operation{PcieOperation::PostedWrite};
    PcieDirection request_direction{PcieDirection::HostToDevice};
    PcieOrdering ordering{PcieOrdering::VisibilityDependency};
    std::uint32_t path_id{0};
    std::uint64_t ordering_domain{0};
    std::uint64_t useful_bytes{0};
    std::uint64_t transferred_bytes{0};
    std::uint64_t host_store_bytes{0};
    std::uint64_t request_tlps{0};
    std::uint64_t completion_tlps{0};
    PcieDirectionAccounting host_to_device;
    PcieDirectionAccounting device_to_host;
    PcieWaitAccounting waits;
    PcieServiceDelayAccounting service_delay;
    PciePathDelayAccounting path_delay;
    PciePathProfileAccounting path_profiles;
    std::uint64_t latency_samples_used{0};
    Picoseconds submitted_at_ps{0};
    Picoseconds first_issue_at_ps{0};
    Picoseconds request_finished_at_ps{0};
    // Present only for a non-posted read response. For a transfer split into
    // multiple MRds this is the first response-ready timestamp. Posted writes
    // have no PCIe transaction-layer completion; completed_at_ps is modeled
    // visibility.
    std::optional<Picoseconds> completion_ready_at_ps;
    Picoseconds completed_at_ps{0};
};

struct PcieClassAccounting {
    std::uint64_t transactions{0};
    std::uint64_t useful_bytes{0};
    std::uint64_t transferred_bytes{0};
    std::uint64_t host_store_bytes{0};
    PcieDirectionAccounting host_to_device;
    PcieDirectionAccounting device_to_host;
    PcieWaitAccounting waits;
    PcieServiceDelayAccounting service_delay;
    PciePathDelayAccounting path_delay;
    PciePathProfileAccounting path_profiles;
    std::uint64_t latency_samples_used{0};
};

// One endpoint identity's share of the fabric, split by the role it played.
// Because an identity can never be reclaimed, one row belongs to exactly one
// device for the fabric's whole lifetime, and a row survives its device so a
// run record stays complete after teardown.
struct PcieEndpointRoleAccounting {
    std::uint64_t transactions{0};
    std::uint64_t useful_bytes{0};
    std::uint64_t transferred_bytes{0};
    PcieDirectionAccounting host_to_device;
    PcieDirectionAccounting device_to_host;
};

struct PcieEndpointAccounting {
    PcieEndpointId endpoint_id{0};
    PcieDeviceKind device_kind{PcieDeviceKind::Host};
    PcieEndpointLifecycle lifecycle{PcieEndpointLifecycle::Attached};
    PcieEndpointRoleAccounting requester;
    PcieEndpointRoleAccounting completer;
};

class PcieFabric {
public:
    class Plan {
    public:
        ~Plan();
        Plan(Plan&&) noexcept;
        Plan& operator=(Plan&&) noexcept;

        Plan(const Plan&) = delete;
        Plan& operator=(const Plan&) = delete;

    private:
        class Impl;
        explicit Plan(std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> impl_;
        friend class PcieFabric;
    };

    explicit PcieFabric(PcieFabricConfig config);
    ~PcieFabric();

    PcieFabric(const PcieFabric&) = delete;
    PcieFabric& operator=(const PcieFabric&) = delete;
    // Plans and bound WorkQueues use this object's stable address. The fabric
    // must outlive them and cannot be moved in v1.
    PcieFabric(PcieFabric&&) = delete;
    PcieFabric& operator=(PcieFabric&&) = delete;

    // A plan owns a complete private fabric snapshot. Scheduling failures or
    // discarding a plan cannot mutate the shared fabric. Commit rejects a
    // stale snapshot before swapping any state.
    Plan beginPlan() const;
    PcieTransactionResult schedule(
        Plan& plan,
        const PcieTransactionRequest& request);
    PcieTransactionResult schedule(
        Plan& plan,
        const PcieTransactionRequest& request,
        const PcieEndpointAttribution& attribution);
    void commit(Plan&& plan);
    PcieTransactionResult submit(const PcieTransactionRequest& request);
    PcieTransactionResult submit(
        const PcieTransactionRequest& request,
        const PcieEndpointAttribution& attribution);

    PcieFabricConfig config() const;
    std::uint64_t generation() const noexcept;
    PcieClassAccounting accounting(PcieServiceClass service_class) const;
    PcieClassAccounting totalAccounting() const;
    // Attached identities in ascending order, starting with the configured
    // host endpoint when it is nonzero.
    std::vector<PcieEndpointId> attachedEndpoints() const;
    // Attached GPU devices in ascending endpoint_id order.
    std::vector<const GpuDevice*> attachedGpuDevices() const;
    // Every identity this fabric has ever handed out, attached or released, in
    // ascending order. Summing endpointAccounting over this list reproduces the
    // attributed counters below, which is what keeps the conservation identity
    // externally checkable after a device is torn down.
    std::vector<PcieEndpointId> knownEndpoints() const;
    std::optional<PcieDeviceKind> attachedEndpointKind(
        PcieEndpointId endpoint_id) const noexcept;
    std::optional<PcieEndpointLifecycle> endpointLifecycle(
        PcieEndpointId endpoint_id) const noexcept;
    // Zero rows for a known endpoint that has not been charged yet. Rejects an
    // identity this fabric never handed out.
    PcieEndpointAccounting endpointAccounting(
        PcieEndpointId endpoint_id) const;
    std::uint64_t attributedRequesterTransactions() const noexcept;
    std::uint64_t attributedCompleterTransactions() const noexcept;
    std::uint64_t attributedUsefulBytes() const noexcept;
    std::uint64_t attributedTransferredBytes() const noexcept;
    void validateInvariants() const;

private:
    void claimOrderingDomains(
        PcieEndpointOwnerToken owner,
        std::uint64_t submission_domain,
        std::uint64_t completion_domain);
    void releaseOrderingDomains(
        PcieEndpointOwnerToken owner,
        std::uint64_t submission_domain,
        std::uint64_t completion_domain) noexcept;
    void rollbackOrderingDomains(
        PcieEndpointOwnerToken owner,
        std::uint64_t submission_domain,
        std::uint64_t completion_domain) noexcept;
    void claimOrderingDomain(
        PcieEndpointOwnerToken owner,
        std::uint64_t ordering_domain);
    void releaseOrderingDomain(
        PcieEndpointOwnerToken owner,
        std::uint64_t ordering_domain) noexcept;
    void rollbackOrderingDomain(
        PcieEndpointOwnerToken owner,
        std::uint64_t ordering_domain) noexcept;
    bool orderingDomainClaimedByOther(
        PcieEndpointOwnerToken owner,
        std::uint64_t ordering_domain) const noexcept;
    void claimEndpoint(
        PcieEndpointOwnerToken owner,
        PcieEndpointId endpoint_id,
        PcieDeviceKind device_kind);
    void releaseEndpoint(
        PcieEndpointOwnerToken owner,
        PcieEndpointId endpoint_id) noexcept;
    bool endpointClaimedBy(
        PcieEndpointOwnerToken owner,
        PcieEndpointId endpoint_id) const noexcept;
    // Devices sharing one fabric share one caller clock. The fabric is a
    // single contended resource whose reservation calendar only moves forward,
    // so a device operation timestamped before another device's last operation
    // would be charged the intervening backlog. Rather than absorb that
    // silently, every device entry point that can schedule fabric work
    // validates against this clock and advances it only after it succeeds.
    void validateSharedCallerTime(Picoseconds now_ps) const;
    void observeSharedCallerTime(Picoseconds now_ps);
    void registerAttachedGpu(
        PcieEndpointId endpoint_id,
        const GpuDevice* device);
    void unregisterAttachedGpu(
        PcieEndpointId endpoint_id,
        const GpuDevice* device) noexcept;

    class Impl;
    class OrderingDomainClaims;
    class EndpointClaims;
    class AttachedGpuRegistry;
    std::unique_ptr<Impl> impl_;
    std::unique_ptr<OrderingDomainClaims> ordering_domain_claims_;
    std::unique_ptr<EndpointClaims> endpoint_claims_;
    std::unique_ptr<AttachedGpuRegistry> attached_gpus_;
    Picoseconds shared_caller_time_ps_{0};
    friend class GpuDevice;
    friend class RnicDevice;
};

const char* toString(PcieServiceClass service_class) noexcept;
const char* toString(PcieOperation operation) noexcept;
const char* toString(PcieDirection direction) noexcept;
const char* toString(PcieAnalyticalDelayKind kind) noexcept;
const char* toString(PcieDeviceKind device_kind) noexcept;
const char* toString(PcieEndpointLifecycle lifecycle) noexcept;

}  // namespace simllm::rnic

#endif  // SIMLLM_RNIC_PCIE_FABRIC_H
