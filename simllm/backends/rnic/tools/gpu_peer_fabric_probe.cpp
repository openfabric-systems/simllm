#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fake_network.h"
#include "simllm/rnic/gpu_device.h"
#include "simllm/rnic/rnic_device.h"
#include "simllm/rnic/session_record.h"

namespace {

using simllm::rnic::CompletionEntry;
using simllm::rnic::CompletionStatus;
using simllm::rnic::GpuDevice;
using simllm::rnic::GpuDeviceAttachments;
using simllm::rnic::GpuDeviceConfig;
using simllm::rnic::GpuFabricTransfer;
using simllm::rnic::GpuFabricTransferRecord;
using simllm::rnic::GpuPeerFabricRoute;
using simllm::rnic::HostMemoryAccessRecord;
using simllm::rnic::HostMemoryAllocation;
using simllm::rnic::HostMemoryObjectKind;
using simllm::rnic::HostMemoryOwnerKind;
using simllm::rnic::NetworkEvent;
using simllm::rnic::NetworkPort;
using simllm::rnic::NetworkSubmitResult;
using simllm::rnic::NetworkSubmitStatus;
using simllm::rnic::NetworkToken;
using simllm::rnic::NetworkTxDescriptor;
using simllm::rnic::PcieAnalyticalDelayKind;
using simllm::rnic::PcieAnalyticalDelayProfile;
using simllm::rnic::PcieClassAccounting;
using simllm::rnic::PcieDeviceKind;
using simllm::rnic::PcieDirection;
using simllm::rnic::PcieEndpointAccounting;
using simllm::rnic::PcieEndpointAttribution;
using simllm::rnic::PcieEndpointId;
using simllm::rnic::PcieEndpointKind;
using simllm::rnic::PcieFabric;
using simllm::rnic::PcieFabricConfig;
using simllm::rnic::PcieOperation;
using simllm::rnic::PcieOrdering;
using simllm::rnic::PciePathConfig;
using simllm::rnic::PcieServiceClass;
using simllm::rnic::PcieTransactionRequest;
using simllm::rnic::PcieTransactionResult;
using simllm::rnic::Picoseconds;
using simllm::rnic::RnicDevice;
using simllm::rnic::RnicDeviceAttachments;
using simllm::rnic::RnicDeviceConfig;
using simllm::rnic::RnicSessionConfigRecord;
using simllm::rnic::VirtualHostMemory;
using simllm::rnic::VirtualHostMemoryConfig;
using simllm::rnic::WorkRequest;
using simllm::rnic::WorkRequestDataMemory;
using simllm::rnic::WqeId;
using simllm::rnic::WqeOpcode;
using simllm::rnic::WqeRecord;
using simllm::rnic::kNetworkPortAbiVersionV1;
using simllm::rnic::kPcieProbabilityScalePpm;
using simllm::rnic::makeStructuralSessionConfigRecord;
using simllm::rnic::renderRnicSessionConfigJson;
using simllm::rnic::toString;

constexpr PcieEndpointId kHostEndpoint = 4000;
constexpr PcieEndpointId kNicEndpoint = 4001;
constexpr PcieEndpointId kSrcGpuEndpoint = 4002;
constexpr PcieEndpointId kDstGpuEndpoint = 4003;
constexpr std::uint64_t kNicOwner = 920;
constexpr std::uint64_t kSrcGpuOwner = 930;
constexpr std::uint64_t kDstGpuOwner = 940;
constexpr std::uint64_t kSrcGpuOrderingDomain = 31;
constexpr std::uint64_t kDstGpuOrderingDomain = 32;
constexpr std::uint64_t kSharedNamespace = 10;
constexpr std::uint32_t kQpn = 19;
constexpr std::uint64_t kSqId = 201;
constexpr std::uint64_t kRqId = 202;
constexpr std::uint64_t kCqId = 203;
constexpr std::uint32_t kNicMkey = 177;
constexpr std::uint32_t kSrcGpuMkey = 511;
constexpr std::uint32_t kDstGpuMkey = 512;
constexpr std::uint64_t kQpcAllocation = 21;
constexpr std::uint64_t kSqAllocation = 22;
constexpr std::uint64_t kRqAllocation = 23;
constexpr std::uint64_t kCqAllocation = 24;
constexpr std::uint64_t kDoorbellAllocation = 25;
constexpr std::uint64_t kNicDataAllocation = 26;
constexpr std::uint64_t kSrcGpuHostBounceAlloc = 39;
constexpr std::uint64_t kSrcGpuLocalAlloc = 40;
constexpr std::uint64_t kDstGpuLocalAlloc = 41;
constexpr std::uint32_t kRnicRequester = 9100;
constexpr std::uint32_t kSrcGpuRequester = 9200;
constexpr std::uint32_t kDstGpuRequester = 9201;
constexpr std::uint64_t kRegionBytes = 65536;
constexpr std::uint32_t kMmioPathId = 1;
constexpr std::uint32_t kHostPathId = 2;
constexpr std::uint32_t kGpuPathId = 3;

template <typename T>
T required(const std::optional<T>& value, const char* field) {
    if (!value.has_value()) {
        throw std::logic_error(std::string("missing native field: ") + field);
    }
    return *value;
}

const char* completionStatusName(CompletionStatus status) {
    switch (status) {
    case CompletionStatus::Success:
        return "success";
    case CompletionStatus::TransportError:
        return "transport_error";
    case CompletionStatus::NetworkRejected:
        return "network_rejected";
    }
    throw std::logic_error("unknown completion status");
}

PcieAnalyticalDelayProfile fixedDelay(Picoseconds mean_ps) {
    PcieAnalyticalDelayProfile profile;
    if (mean_ps == 0) {
        profile.kind = PcieAnalyticalDelayKind::Disabled;
        return profile;
    }
    profile.kind = PcieAnalyticalDelayKind::Fixed;
    profile.incidence_probability_ppm = kPcieProbabilityScalePpm;
    profile.mean_ps = mean_ps;
    return profile;
}

PcieFabricConfig buildFabricConfig(
    std::uint16_t lane_count,
    Picoseconds gpu_base_latency_ps = 0,
    Picoseconds read_completion_latency_ps = 0,
    std::uint32_t max_outstanding_reads = 64,
    Picoseconds gpu_switch_penalty_ps = 0,
    Picoseconds gpu_acs_penalty_ps = 0,
    Picoseconds host_numa_penalty_ps = 0) {
    PcieFabricConfig config = simllm::rnic::defaultPcieFabricConfig();
    config.lane_count = lane_count;
    config.host_endpoint_id = kHostEndpoint;
    config.max_outstanding_read_requests = max_outstanding_reads;
    config.read_completion_latency_ps.samples_ps = {read_completion_latency_ps};
    if (host_numa_penalty_ps != 0) {
        config.paths[1].analytical_penalties.numa =
            fixedDelay(host_numa_penalty_ps);
    }
    PciePathConfig gpu_path;
    gpu_path.path_id = kGpuPathId;
    gpu_path.endpoint = PcieEndpointKind::GpuMemory;
    gpu_path.base_latency_ps = gpu_base_latency_ps;
    gpu_path.analytical_penalties.switch_path =
        fixedDelay(gpu_switch_penalty_ps);
    gpu_path.analytical_penalties.acs = fixedDelay(gpu_acs_penalty_ps);
    config.paths.push_back(gpu_path);
    return config;
}

HostMemoryAllocation makeAllocation(
    std::uint64_t allocation_id,
    std::uint64_t device_owner_id,
    HostMemoryObjectKind object_kind,
    HostMemoryOwnerKind owner_kind,
    std::uint64_t owner_id,
    PcieEndpointKind endpoint,
    std::uint32_t path_id,
    std::uint64_t virtual_base,
    std::uint64_t physical_base,
    std::uint64_t slot,
    std::size_t page_count,
    std::uint64_t length_bytes,
    std::optional<std::uint32_t> mkey = std::nullopt) {
    constexpr std::uint64_t page_size = 4096;
    HostMemoryAllocation allocation;
    allocation.allocation_id = allocation_id;
    allocation.device_owner_id = device_owner_id;
    allocation.object_kind = object_kind;
    allocation.owner_kind = owner_kind;
    allocation.owner_id = owner_id;
    allocation.endpoint = endpoint;
    allocation.path_id = path_id;
    allocation.virtual_address = virtual_base + slot * 16 * page_size;
    allocation.length_bytes = length_bytes;
    allocation.pages.page_size_bytes = page_size;
    for (std::size_t page = 0; page < page_count; ++page) {
        allocation.pages.physical_page_addresses.push_back(
            physical_base + (slot * 16 + page) * page_size);
    }
    allocation.mkey = mkey;
    return allocation;
}

RnicDeviceConfig buildNicConfig(const PcieFabricConfig& fabric_cfg) {
    constexpr std::uint64_t virtual_base = UINT64_C(0x300000000);
    constexpr std::uint64_t physical_base = UINT64_C(0x400000000);
    RnicDeviceConfig config;
    config.identity.qpn = kQpn;
    config.identity.policy_context_token = 2900;
    config.work_queue.sq_id = kSqId;
    config.work_queue.cq_id = kCqId;
    config.work_queue.source = 7;
    config.work_queue.qpn = kQpn;
    config.work_queue.policy_context_token = 2900;
    config.work_queue.sq_depth = 16;
    config.work_queue.cq_depth = 16;
    config.dma.enabled = true;
    config.dma.fabric = fabric_cfg;
    config.dma.shared_ordering_domain_namespace = kSharedNamespace;
    config.dma.fabric_endpoint_id = kNicEndpoint;
    config.network.enabled = true;
    config.network.abi_version = kNetworkPortAbiVersionV1;
    config.host_memory.enabled = true;
    config.host_memory.device_owner_id = kNicOwner;
    config.host_memory.work_queue.qpc_icm_allocation_id = kQpcAllocation;
    config.host_memory.work_queue.sq_ring_allocation_id = kSqAllocation;
    config.host_memory.work_queue.rq_ring_allocation_id = kRqAllocation;
    config.host_memory.work_queue.cq_ring_allocation_id = kCqAllocation;
    config.host_memory.work_queue.doorbell_record_allocation_id =
        kDoorbellAllocation;
    config.host_memory.allocations = {
        makeAllocation(
            kQpcAllocation,
            kNicOwner,
            HostMemoryObjectKind::QpcIcm,
            HostMemoryOwnerKind::QueuePair,
            kQpn,
            PcieEndpointKind::HostPinnedMemory,
            kHostPathId,
            virtual_base,
            physical_base,
            1,
            1,
            256),
        makeAllocation(
            kSqAllocation,
            kNicOwner,
            HostMemoryObjectKind::SqRing,
            HostMemoryOwnerKind::SendQueue,
            kSqId,
            PcieEndpointKind::HostPinnedMemory,
            kHostPathId,
            virtual_base,
            physical_base,
            2,
            1,
            16 * 64),
        makeAllocation(
            kRqAllocation,
            kNicOwner,
            HostMemoryObjectKind::RqRing,
            HostMemoryOwnerKind::ReceiveQueue,
            kRqId,
            PcieEndpointKind::HostPinnedMemory,
            kHostPathId,
            virtual_base,
            physical_base,
            3,
            1,
            16 * 64),
        makeAllocation(
            kCqAllocation,
            kNicOwner,
            HostMemoryObjectKind::CqRing,
            HostMemoryOwnerKind::CompletionQueue,
            kCqId,
            PcieEndpointKind::HostPinnedMemory,
            kHostPathId,
            virtual_base,
            physical_base,
            4,
            1,
            16 * 64),
        makeAllocation(
            kDoorbellAllocation,
            kNicOwner,
            HostMemoryObjectKind::DoorbellRecord,
            HostMemoryOwnerKind::SendQueue,
            kSqId,
            PcieEndpointKind::HostPinnedMemory,
            kHostPathId,
            virtual_base,
            physical_base,
            5,
            1,
            4),
        makeAllocation(
            kNicDataAllocation,
            kNicOwner,
            HostMemoryObjectKind::DataRegion,
            HostMemoryOwnerKind::MemoryRegion,
            kNicMkey,
            PcieEndpointKind::HostPinnedMemory,
            kHostPathId,
            virtual_base,
            physical_base,
            6,
            16,
            kRegionBytes,
            kNicMkey),
    };
    config.submission.producer_id = 7101;
    config.submission.cq_consumer_id = 8101;
    config.submission.rnic_requester_id = kRnicRequester;
    return config;
}

GpuDeviceConfig buildSrcGpuConfig(
    const PcieFabricConfig& fabric_cfg,
    GpuPeerFabricRoute peer_route,
    bool include_host_bounce_region = false,
    std::vector<std::uint64_t> grants = {}) {
    constexpr std::uint64_t virtual_base = UINT64_C(0x500000000);
    constexpr std::uint64_t physical_base = UINT64_C(0x600000000);
    GpuDeviceConfig config;
    config.identity.gpu_id = 1;
    config.identity.requester_id = kSrcGpuRequester;
    config.fabric.enabled = true;
    config.fabric.fabric = fabric_cfg;
    config.fabric.endpoint_id = kSrcGpuEndpoint;
    config.fabric.ordering_domain = kSrcGpuOrderingDomain;
    config.fabric.peer_route = peer_route;
    config.memory.enabled = true;
    config.memory.device_owner_id = kSrcGpuOwner;
    if (include_host_bounce_region) {
        config.memory.allocations.push_back(makeAllocation(
            kSrcGpuHostBounceAlloc,
            kSrcGpuOwner,
            HostMemoryObjectKind::DataRegion,
            HostMemoryOwnerKind::MemoryRegion,
            kSrcGpuMkey,
            PcieEndpointKind::HostPinnedMemory,
            kHostPathId,
            virtual_base,
            physical_base,
            1,
            16,
            kRegionBytes,
            kSrcGpuMkey));
    }
    config.memory.allocations.push_back(makeAllocation(
        kSrcGpuLocalAlloc,
        kSrcGpuOwner,
        HostMemoryObjectKind::DataRegion,
        HostMemoryOwnerKind::MemoryRegion,
        kSrcGpuMkey + 10,
        PcieEndpointKind::GpuMemory,
        kGpuPathId,
        virtual_base,
        physical_base,
        2,
        16,
        kRegionBytes,
        kSrcGpuMkey + 10));
    config.memory.peer_read_grants = std::move(grants);
    return config;
}

GpuDeviceConfig buildDstGpuConfig(
    const PcieFabricConfig& fabric_cfg,
    std::vector<std::uint64_t> grants,
    GpuPeerFabricRoute peer_route = GpuPeerFabricRoute::Disabled) {
    constexpr std::uint64_t virtual_base = UINT64_C(0x700000000);
    constexpr std::uint64_t physical_base = UINT64_C(0x800000000);
    GpuDeviceConfig config;
    config.identity.gpu_id = 2;
    config.identity.requester_id = kDstGpuRequester;
    config.fabric.enabled = true;
    config.fabric.fabric = fabric_cfg;
    config.fabric.endpoint_id = kDstGpuEndpoint;
    config.fabric.ordering_domain = kDstGpuOrderingDomain;
    config.fabric.peer_route = peer_route;
    config.memory.enabled = true;
    config.memory.device_owner_id = kDstGpuOwner;
    config.memory.allocations = {
        makeAllocation(
            kDstGpuLocalAlloc,
            kDstGpuOwner,
            HostMemoryObjectKind::DataRegion,
            HostMemoryOwnerKind::MemoryRegion,
            kDstGpuMkey,
            PcieEndpointKind::GpuMemory,
            kGpuPathId,
            virtual_base,
            physical_base,
            1,
            16,
            kRegionBytes,
            kDstGpuMkey),
    };
    config.memory.peer_read_grants = std::move(grants);
    return config;
}

struct IssuedExtent {
    NetworkToken token{0};
    WqeId wqe_id{0};
    Picoseconds accepted_at_ps{0};
    Picoseconds port_tx_at_ps{0};
    std::uint64_t payload_bytes{0};
};

struct TerminalExtent {
    NetworkToken token{0};
    WqeId wqe_id{0};
    Picoseconds at_ps{0};
};

class ObservedV1Port final : public NetworkPort {
public:
    ObservedV1Port(std::uint64_t payload_bytes, std::uint64_t link_rate_gbps)
        : inner_(1, (payload_bytes * UINT64_C(8000)) / link_rate_gbps) {}

    NetworkSubmitResult trySubmit(
        const NetworkTxDescriptor& descriptor,
        Picoseconds now_ps) override {
        NetworkSubmitResult result = inner_.trySubmit(descriptor, now_ps);
        if (result.status == NetworkSubmitStatus::Accepted) {
            live_.insert(result.token);
            issued_.push_back(IssuedExtent{
                result.token,
                descriptor.wqe_id,
                now_ps,
                now_ps,
                descriptor.payload_bytes,
            });
        }
        return result;
    }

    std::optional<Picoseconds> nextEventTime() const {
        return inner_.nextCompletionTime();
    }

    std::vector<NetworkEvent> takeDue(Picoseconds now_ps) {
        std::vector<NetworkEvent> events = inner_.takeDue(now_ps);
        for (const NetworkEvent& ev : events) {
            live_.erase(ev.token);
            terminals_.push_back(TerminalExtent{
                ev.token,
                ev.wqe_id,
                ev.event_time_ps,
            });
        }
        return events;
    }

    const std::vector<IssuedExtent>& issued() const noexcept { return issued_; }
    const std::vector<TerminalExtent>& terminals() const noexcept {
        return terminals_;
    }
    const std::set<NetworkToken>& live() const noexcept { return live_; }

private:
    simllm::rnic::testing::FakeNetworkPort inner_;
    std::set<NetworkToken> live_;
    std::vector<IssuedExtent> issued_;
    std::vector<TerminalExtent> terminals_;
};

std::optional<Picoseconds> earlierTime(
    std::optional<Picoseconds> lhs,
    std::optional<Picoseconds> rhs) {
    if (!lhs.has_value()) {
        return rhs;
    }
    if (!rhs.has_value()) {
        return lhs;
    }
    return std::min(*lhs, *rhs);
}

struct DrivenCellOutput {
    std::vector<CompletionEntry> completions;
    Picoseconds jct_ps{0};
};

DrivenCellOutput driveComposedDmaCell(
    RnicDevice& nic,
    ObservedV1Port& port,
    Picoseconds start_ps) {
    DrivenCellOutput out;
    Picoseconds now_ps = start_ps;
    nic.progress(now_ps);
    std::size_t guard = 0;
    while (nic.hasPendingPhysicalWork()) {
        if (++guard > 10000) {
            throw std::logic_error("DMA composed cell did not quiesce");
        }
        if (nic.fatal()) {
            throw std::logic_error("DMA composed cell entered fatal state");
        }
        const std::optional<Picoseconds> next =
            earlierTime(nic.nextEventTime(), port.nextEventTime());
        if (!next.has_value() || *next < now_ps) {
            throw std::logic_error("DMA composed cell lost causal progress");
        }
        now_ps = *next;
        for (const NetworkEvent& ev : port.takeDue(now_ps)) {
            nic.onNetworkEvent(ev);
        }
        nic.progress(now_ps);
        std::vector<CompletionEntry> batch = nic.pollCompletionQueue(
            std::numeric_limits<std::size_t>::max(), now_ps);
        if (!batch.empty()) {
            out.jct_ps = now_ps;
            out.completions.insert(
                out.completions.end(), batch.begin(), batch.end());
        }
    }
    return out;
}

Picoseconds singleHopPostedWritePs(
    std::uint64_t payload_bytes,
    std::uint16_t lane_count,
    Picoseconds base_latency_ps) {
    PcieFabricConfig cfg = buildFabricConfig(lane_count, base_latency_ps);
    cfg.paths[1].base_latency_ps = base_latency_ps;
    auto fabric = std::make_shared<PcieFabric>(cfg);
    auto registry = std::make_shared<VirtualHostMemory>(
        VirtualHostMemoryConfig{});
    GpuDeviceAttachments att;
    att.shared_pcie_fabric = fabric;
    att.shared_memory = registry;
    GpuDevice src(
        buildSrcGpuConfig(cfg, GpuPeerFabricRoute::Disabled, true), att);
    GpuFabricTransfer transfer;
    transfer.allocation_id = kSrcGpuHostBounceAlloc;
    transfer.client_token = 1;
    transfer.service_class = PcieServiceClass::PayloadWrite;
    transfer.operation = PcieOperation::PostedWrite;
    transfer.ordering = PcieOrdering::Independent;
    transfer.transfer_bytes = payload_bytes;
    return src.transfer(transfer).completed_at_ps;
}

std::string renderE1PostedWriteJson() {
    std::ostringstream out;
    out << "[";
    bool first = true;
    for (const std::uint64_t payload :
         {UINT64_C(256), UINT64_C(4096), UINT64_C(16384)}) {
        for (const std::uint16_t lanes :
             {std::uint16_t{16}, std::uint16_t{8}}) {
            for (const Picoseconds sw_ps :
                 {Picoseconds{0}, Picoseconds{120000}}) {
                const PcieFabricConfig cfg =
                    buildFabricConfig(lanes, sw_ps, 0);
                auto fabric = std::make_shared<PcieFabric>(cfg);
                auto registry = std::make_shared<VirtualHostMemory>(
                    VirtualHostMemoryConfig{});
                GpuDeviceAttachments att;
                att.shared_pcie_fabric = fabric;
                att.shared_memory = registry;
                GpuDevice src(
                    buildSrcGpuConfig(cfg, GpuPeerFabricRoute::PcieSwitchP2p),
                    att);
                GpuDevice dst(buildDstGpuConfig(cfg, {kSrcGpuOwner}), att);

                GpuFabricTransfer req;
                req.allocation_id = kDstGpuLocalAlloc;
                req.client_token = 100;
                req.service_class = PcieServiceClass::PayloadWrite;
                req.operation = PcieOperation::PostedWrite;
                req.ordering = PcieOrdering::Independent;
                req.transfer_bytes = payload;
                req.peer_device_owner_id = kDstGpuOwner;
                const GpuFabricTransferRecord rec = src.transfer(req);

                src.validateInvariants();
                dst.validateInvariants();
                fabric->validateInvariants();
                registry->validateInvariants();

                const PcieClassAccounting total = fabric->totalAccounting();
                const PcieEndpointAccounting host =
                    fabric->endpointAccounting(kHostEndpoint);
                const PcieEndpointAccounting src_acc =
                    fabric->endpointAccounting(kSrcGpuEndpoint);
                const PcieEndpointAccounting dst_acc =
                    fabric->endpointAccounting(kDstGpuEndpoint);
                const Picoseconds single_hop_ps =
                    singleHopPostedWritePs(payload, lanes, sw_ps);

                if (!first) {
                    out << ",";
                }
                first = false;
                out << "{"
                    << "\"payload_bytes\":" << payload << ","
                    << "\"lane_count\":" << lanes << ","
                    << "\"switch_base_latency_ps\":" << sw_ps << ","
                    << "\"request_direction\":\""
                    << toString(rec.request_direction) << "\","
                    << "\"requester_endpoint_id\":"
                    << rec.requester_endpoint_id << ","
                    << "\"completer_endpoint_id\":"
                    << rec.completer_endpoint_id << ","
                    << "\"completer_kind\":\"" << toString(rec.completer_kind)
                    << "\","
                    << "\"modeled_link_bytes\":" << rec.modeled_link_bytes
                    << ","
                    << "\"d2h_modeled_link_bytes\":"
                    << total.device_to_host.modeled_link_bytes << ","
                    << "\"h2d_modeled_link_bytes\":"
                    << total.host_to_device.modeled_link_bytes << ","
                    << "\"completed_at_ps\":" << rec.completed_at_ps << ","
                    << "\"single_hop_completed_at_ps\":" << single_hop_ps
                    << ","
                    << "\"host_requester_tx\":" << host.requester.transactions
                    << ","
                    << "\"host_completer_tx\":" << host.completer.transactions
                    << ","
                    << "\"host_requester_bytes\":"
                    << host.requester.useful_bytes << ","
                    << "\"host_completer_bytes\":"
                    << host.completer.useful_bytes << ","
                    << "\"gpu4002_requester_tx\":"
                    << src_acc.requester.transactions << ","
                    << "\"gpu4002_requester_useful_bytes\":"
                    << src_acc.requester.useful_bytes << ","
                    << "\"gpu4003_completer_tx\":"
                    << dst_acc.completer.transactions << ","
                    << "\"gpu4003_completer_useful_bytes\":"
                    << dst_acc.completer.useful_bytes << ","
                    << "\"attributed_requester_tx\":"
                    << fabric->attributedRequesterTransactions() << ","
                    << "\"attributed_completer_tx\":"
                    << fabric->attributedCompleterTransactions() << ","
                    << "\"attributed_useful_bytes\":"
                    << fabric->attributedUsefulBytes() << ","
                    << "\"total_transactions\":" << total.transactions << ","
                    << "\"total_useful_bytes\":" << total.useful_bytes << ","
                    << "\"qpc_transactions\":"
                    << fabric->accounting(PcieServiceClass::QpcIcm)
                           .transactions
                    << ","
                    << "\"mtt_mpt_transactions\":"
                    << fabric->accounting(PcieServiceClass::MttMpt)
                           .transactions
                    << ","
                    << "\"invariants_valid\":true"
                    << "}";
            }
        }
    }
    out << "]";
    return out.str();
}

std::string renderE2NonPostedReadJson() {
    std::ostringstream out;
    out << "[";
    bool first = true;
    for (const std::uint64_t payload :
         {UINT64_C(512), UINT64_C(4096), UINT64_C(16384)}) {
        for (const std::uint16_t lanes :
             {std::uint16_t{16}, std::uint16_t{8}}) {
            for (const auto& latencies :
                 {std::pair<Picoseconds, Picoseconds>{0, 0},
                  std::pair<Picoseconds, Picoseconds>{120000, 40000}}) {
                const PcieFabricConfig cfg = buildFabricConfig(
                    lanes, latencies.first, latencies.second, 64);
                auto fabric = std::make_shared<PcieFabric>(cfg);
                auto registry = std::make_shared<VirtualHostMemory>(
                    VirtualHostMemoryConfig{});
                GpuDeviceAttachments att;
                att.shared_pcie_fabric = fabric;
                att.shared_memory = registry;
                GpuDevice src(
                    buildSrcGpuConfig(cfg, GpuPeerFabricRoute::PcieSwitchP2p),
                    att);
                GpuDevice dst(buildDstGpuConfig(cfg, {kSrcGpuOwner}), att);

                GpuFabricTransfer req;
                req.allocation_id = kDstGpuLocalAlloc;
                req.client_token = 200;
                req.service_class = PcieServiceClass::PayloadRead;
                req.operation = PcieOperation::NonPostedRead;
                req.ordering = PcieOrdering::Independent;
                req.transfer_bytes = payload;
                req.peer_device_owner_id = kDstGpuOwner;
                const GpuFabricTransferRecord rec = src.transfer(req);

                src.validateInvariants();
                dst.validateInvariants();
                fabric->validateInvariants();
                registry->validateInvariants();

                const PcieClassAccounting total = fabric->totalAccounting();
                const PcieEndpointAccounting host =
                    fabric->endpointAccounting(kHostEndpoint);
                const PcieEndpointAccounting src_acc =
                    fabric->endpointAccounting(kSrcGpuEndpoint);
                const PcieEndpointAccounting dst_acc =
                    fabric->endpointAccounting(kDstGpuEndpoint);

                if (!first) {
                    out << ",";
                }
                first = false;
                out << "{"
                    << "\"payload_bytes\":" << payload << ","
                    << "\"lane_count\":" << lanes << ","
                    << "\"switch_base_latency_ps\":" << latencies.first << ","
                    << "\"read_completion_latency_ps\":" << latencies.second
                    << ","
                    << "\"request_direction\":\""
                    << toString(rec.request_direction) << "\","
                    << "\"requester_endpoint_id\":"
                    << rec.requester_endpoint_id << ","
                    << "\"completer_endpoint_id\":"
                    << rec.completer_endpoint_id << ","
                    << "\"completer_kind\":\"" << toString(rec.completer_kind)
                    << "\","
                    << "\"modeled_link_bytes\":" << rec.modeled_link_bytes
                    << ","
                    << "\"d2h_modeled_link_bytes\":"
                    << total.device_to_host.modeled_link_bytes << ","
                    << "\"h2d_modeled_link_bytes\":"
                    << total.host_to_device.modeled_link_bytes << ","
                    << "\"completion_ready_at_ps\":"
                    << required(
                           rec.completion_ready_at_ps,
                           "completion_ready_at_ps")
                    << ","
                    << "\"completed_at_ps\":" << rec.completed_at_ps << ","
                    << "\"outstanding_read_wait_ps\":"
                    << rec.outstanding_read_wait_ps << ","
                    << "\"host_requester_tx\":" << host.requester.transactions
                    << ","
                    << "\"host_completer_tx\":" << host.completer.transactions
                    << ","
                    << "\"host_requester_bytes\":"
                    << host.requester.useful_bytes << ","
                    << "\"host_completer_bytes\":"
                    << host.completer.useful_bytes << ","
                    << "\"gpu4002_requester_tx\":"
                    << src_acc.requester.transactions << ","
                    << "\"gpu4002_requester_useful_bytes\":"
                    << src_acc.requester.useful_bytes << ","
                    << "\"gpu4003_completer_tx\":"
                    << dst_acc.completer.transactions << ","
                    << "\"gpu4003_completer_useful_bytes\":"
                    << dst_acc.completer.useful_bytes << ","
                    << "\"attributed_requester_tx\":"
                    << fabric->attributedRequesterTransactions() << ","
                    << "\"attributed_completer_tx\":"
                    << fabric->attributedCompleterTransactions() << ","
                    << "\"attributed_useful_bytes\":"
                    << fabric->attributedUsefulBytes() << ","
                    << "\"total_transactions\":" << total.transactions << ","
                    << "\"total_useful_bytes\":" << total.useful_bytes << ","
                    << "\"qpc_transactions\":"
                    << fabric->accounting(PcieServiceClass::QpcIcm)
                           .transactions
                    << ","
                    << "\"mtt_mpt_transactions\":"
                    << fabric->accounting(PcieServiceClass::MttMpt)
                           .transactions
                    << ","
                    << "\"invariants_valid\":true"
                    << "}";
            }
        }
    }
    out << "]";
    return out.str();
}

enum class DmaArm {
    GpuDirect,
    HostBounce,
    GpuP2pDirect,
};

const char* dmaArmName(DmaArm arm) {
    switch (arm) {
    case DmaArm::GpuDirect:
        return "gpu_direct";
    case DmaArm::HostBounce:
        return "host_bounce";
    case DmaArm::GpuP2pDirect:
        return "gpu_p2p_direct";
    }
    throw std::logic_error("unknown DMA arm");
}

struct ThreeDeviceDmaRun {
    std::string observation_cell_json;
    std::string ledger_json;
};

ThreeDeviceDmaRun runThreeDeviceDmaCell(
    DmaArm arm,
    std::uint64_t payload_bytes,
    std::uint16_t lane_count,
    std::uint64_t link_rate_gbps,
    Picoseconds host_numa_penalty_ps = 0,
    Picoseconds gpu_switch_penalty_ps = 0) {
    const PcieFabricConfig cfg = buildFabricConfig(
        lane_count,
        0,
        0,
        64,
        gpu_switch_penalty_ps,
        0,
        host_numa_penalty_ps);
    auto fabric = std::make_shared<PcieFabric>(cfg);
    auto registry = std::make_shared<VirtualHostMemory>(
        VirtualHostMemoryConfig{});

    GpuDeviceAttachments gpu_att;
    gpu_att.shared_pcie_fabric = fabric;
    gpu_att.shared_memory = registry;

    GpuDevice src_gpu(
        buildSrcGpuConfig(
            cfg,
            arm == DmaArm::GpuP2pDirect ? GpuPeerFabricRoute::PcieSwitchP2p
                                        : GpuPeerFabricRoute::Disabled,
            arm == DmaArm::HostBounce,
            arm == DmaArm::HostBounce ? std::vector<std::uint64_t>{kNicOwner}
                                      : std::vector<std::uint64_t>{}),
        gpu_att);
    GpuDevice dst_gpu(
        buildDstGpuConfig(cfg, {kNicOwner, kSrcGpuOwner}), gpu_att);

    ObservedV1Port v1_port(payload_bytes, link_rate_gbps);
    RnicDeviceAttachments nic_att;
    nic_att.shared_pcie_fabric = fabric;
    nic_att.shared_host_memory = registry;
    nic_att.network_port = &v1_port;
    RnicDevice nic(buildNicConfig(cfg), nic_att);

    Picoseconds post_at_ps = 0;
    std::size_t staging_transfers = 0;
    Picoseconds staging_completed_ps = 0;
    std::uint64_t staging_link_bytes = 0;
    if (arm == DmaArm::HostBounce) {
        GpuFabricTransfer stage;
        stage.allocation_id = kSrcGpuHostBounceAlloc;
        stage.client_token = 301;
        stage.service_class = PcieServiceClass::PayloadWrite;
        stage.operation = PcieOperation::PostedWrite;
        stage.ordering = PcieOrdering::Independent;
        stage.transfer_bytes = payload_bytes;
        const GpuFabricTransferRecord rec = src_gpu.transfer(stage);
        staging_transfers = 1;
        staging_completed_ps = rec.completed_at_ps;
        staging_link_bytes = rec.modeled_link_bytes;
        post_at_ps = rec.completed_at_ps;
    } else if (arm == DmaArm::GpuP2pDirect) {
        GpuFabricTransfer stage;
        stage.allocation_id = kDstGpuLocalAlloc;
        stage.client_token = 302;
        stage.service_class = PcieServiceClass::PayloadWrite;
        stage.operation = PcieOperation::PostedWrite;
        stage.ordering = PcieOrdering::Independent;
        stage.transfer_bytes = payload_bytes;
        stage.peer_device_owner_id = kDstGpuOwner;
        const GpuFabricTransferRecord rec = src_gpu.transfer(stage);
        staging_transfers = 1;
        staging_completed_ps = rec.completed_at_ps;
        staging_link_bytes = rec.modeled_link_bytes;
        post_at_ps = rec.completed_at_ps;
    }

    WorkRequest wr;
    wr.wr_id = 7001;
    wr.flow_id = 11;
    wr.flow_tag = 3;
    wr.destination = 1;
    wr.payload_bytes = payload_bytes;
    wr.opcode = WqeOpcode::Send;
    wr.signaled = true;
    WorkRequestDataMemory data;
    if (arm == DmaArm::HostBounce) {
        data.allocation_id = kSrcGpuHostBounceAlloc;
        data.mkey = kSrcGpuMkey;
        data.peer_device_owner_id = kSrcGpuOwner;
    } else {
        data.allocation_id = kDstGpuLocalAlloc;
        data.mkey = kDstGpuMkey;
        data.peer_device_owner_id = kDstGpuOwner;
    }
    wr.data_memory = data;
    nic.postSend(wr, post_at_ps);
    nic.ringDoorbell(post_at_ps);
    const DrivenCellOutput output =
        driveComposedDmaCell(nic, v1_port, post_at_ps);

    nic.validateInvariants();
    src_gpu.validateInvariants();
    dst_gpu.validateInvariants();
    fabric->validateInvariants();
    registry->validateInvariants();

    PcieEndpointId payload_completer = 0;
    for (const HostMemoryAccessRecord& access : nic.memoryAccesses()) {
        if (access.object_kind == HostMemoryObjectKind::DataRegion) {
            payload_completer = access.completer_endpoint_id;
        }
    }
    const PcieDeviceKind completer_kind =
        fabric->attachedEndpointKind(payload_completer)
            .value_or(PcieDeviceKind::Host);
    const PcieEndpointAccounting host_acc =
        fabric->endpointAccounting(kHostEndpoint);
    const PcieEndpointAccounting nic_acc =
        fabric->endpointAccounting(kNicEndpoint);
    const PcieEndpointAccounting src_acc =
        fabric->endpointAccounting(kSrcGpuEndpoint);
    const PcieEndpointAccounting dst_acc =
        fabric->endpointAccounting(kDstGpuEndpoint);

    const PcieEndpointId reported_gpu_ep =
        arm == DmaArm::HostBounce ? kSrcGpuEndpoint : kDstGpuEndpoint;
    const std::uint64_t total_gpu_completer_bytes =
        src_acc.completer.useful_bytes + dst_acc.completer.useful_bytes;
    const std::uint64_t total_gpu_requester_bytes =
        src_acc.requester.useful_bytes + dst_acc.requester.useful_bytes;

    std::ostringstream cell;
    cell << "{"
         << "\"cell_family\":\"dma\","
         << "\"payload_bytes\":" << payload_bytes << ","
         << "\"link_rate_gbps\":" << link_rate_gbps << ","
         << "\"doorbell_service_ps\":0,"
         << "\"authority\":{"
         << "\"mode\":\"structural\","
         << "\"native_session_constructed\":1,"
         << "\"native_posts\":1,"
         << "\"legacy_ledger_constructed\":0,"
         << "\"legacy_posts\":0,"
         << "\"legacy_mutations\":0"
         << "},"
         << "\"device\":{"
         << "\"counters\":{"
         << "\"posted_wqes\":" << nic.counters().posted_wqes << ","
         << "\"network_accepted\":" << nic.counters().network_accepted << ","
         << "\"network_delivered\":" << nic.counters().network_delivered << ","
         << "\"network_dropped\":" << nic.counters().network_dropped
         << "},"
         << "\"has_pending_physical_work\":false,"
         << "\"occupied_sq_entries\":0,"
         << "\"completion_queue_depth\":0,"
         << "\"unpublished_wqes\":0,"
         << "\"fatal\":false"
         << "},"
         << "\"dma_evidence\":{"
         << "\"arm\":\"" << dmaArmName(arm) << "\","
         << "\"lane_count\":" << lane_count << ","
         << "\"host_endpoint_id\":" << kHostEndpoint << ","
         << "\"nic_endpoint_id\":" << kNicEndpoint << ","
         << "\"gpu_endpoint_id\":" << reported_gpu_ep << ","
         << "\"payload_completer_endpoint_id\":" << payload_completer << ","
         << "\"payload_completer_kind\":\"" << toString(completer_kind)
         << "\","
         << "\"staging_transfers\":" << staging_transfers << ","
         << "\"staging_completed_ps\":" << staging_completed_ps << ","
         << "\"staging_link_bytes\":" << staging_link_bytes << ","
         << "\"pcie_transactions\":" << fabric->totalAccounting().transactions
         << ","
         << "\"gpu_completer_useful_bytes\":" << total_gpu_completer_bytes
         << ","
         << "\"gpu_requester_useful_bytes\":" << total_gpu_requester_bytes
         << ","
         << "\"nic_requester_useful_bytes\":" << nic_acc.requester.useful_bytes
         << ","
         << "\"host_completer_useful_bytes\":"
         << host_acc.completer.useful_bytes << ","
         << "\"attributed_requester_transactions\":"
         << fabric->attributedRequesterTransactions() << ","
         << "\"attributed_completer_transactions\":"
         << fabric->attributedCompleterTransactions()
         << "},\"port\":{\"issued\":[";
    const auto& issued = v1_port.issued();
    for (std::size_t idx = 0; idx < issued.size(); ++idx) {
        if (idx != 0) {
            cell << ",";
        }
        cell << "{\"token\":" << issued[idx].token
             << ",\"wqe_id\":" << issued[idx].wqe_id
             << ",\"accepted_at_ps\":" << issued[idx].accepted_at_ps
             << ",\"port_tx_at_ps\":" << issued[idx].port_tx_at_ps
             << ",\"payload_bytes\":" << issued[idx].payload_bytes << "}";
    }
    cell << "],\"terminals\":[";
    const auto& terms = v1_port.terminals();
    for (std::size_t idx = 0; idx < terms.size(); ++idx) {
        if (idx != 0) {
            cell << ",";
        }
        cell << "{\"token\":" << terms[idx].token
             << ",\"wqe_id\":" << terms[idx].wqe_id
             << ",\"kind\":\"delivered\""
             << ",\"at_ps\":" << terms[idx].at_ps << "}";
    }
    cell << "],\"live_tokens\":[]},\"wqes\":[";
    const std::vector<WqeRecord>& records = nic.records();
    for (std::size_t ordinal = 0; ordinal < records.size(); ++ordinal) {
        if (ordinal != 0) {
            cell << ",";
        }
        const WqeRecord& rec = records[ordinal];
        Picoseconds port_tx_ps = 0;
        for (const IssuedExtent& item : issued) {
            if (item.wqe_id == rec.wqe_id) {
                port_tx_ps = item.port_tx_at_ps;
            }
        }
        cell << "{\"ordinal\":" << ordinal
             << ",\"wqe_id\":" << rec.wqe_id
             << ",\"eligible_at_ps\":"
             << required(rec.timeline.admitted_at_ps, "admitted_at_ps")
             << ",\"network_accepted_at_ps\":"
             << required(
                    rec.timeline.network_accepted_at_ps,
                    "network_accepted_at_ps")
             << ",\"port_tx_at_ps\":" << port_tx_ps
             << ",\"terminal_kind\":\"delivered\""
             << ",\"terminal_at_ps\":"
             << required(
                    rec.timeline.network_outcome_at_ps,
                    "network_outcome_at_ps")
             << ",\"cqe_status\":\""
             << completionStatusName(
                    required(rec.completion_status, "completion_status"))
             << "\","
             << "\"cqe_visible_at_ps\":"
             << required(rec.timeline.cqe_visible_at_ps, "cqe_visible_at_ps")
             << ",\"polled_at_ps\":"
             << required(rec.timeline.polled_at_ps, "polled_at_ps") << "}";
    }
    cell << "],\"cqe_order\":[" << output.completions.front().wqe_id
         << "],\"jct_ps\":" << output.jct_ps << "}";

    std::ostringstream ledger;
    ledger << "{"
           << "\"arm\":\"" << dmaArmName(arm) << "\","
           << "\"payload_bytes\":" << payload_bytes << ","
           << "\"lane_count\":" << lane_count << ","
           << "\"host_completer_transactions\":"
           << host_acc.completer.transactions << ","
           << "\"host_completer_useful_bytes\":"
           << host_acc.completer.useful_bytes << ","
           << "\"host_requester_transactions\":"
           << host_acc.requester.transactions << ","
           << "\"gpu4002_requester_transactions\":"
           << src_acc.requester.transactions << ","
           << "\"gpu4002_requester_useful_bytes\":"
           << src_acc.requester.useful_bytes << ","
           << "\"gpu4002_completer_transactions\":"
           << src_acc.completer.transactions << ","
           << "\"gpu4003_completer_transactions\":"
           << dst_acc.completer.transactions << ","
           << "\"gpu4003_completer_useful_bytes\":"
           << dst_acc.completer.useful_bytes << ","
           << "\"gpu4003_requester_transactions\":"
           << dst_acc.requester.transactions << ","
           << "\"nic4001_requester_transactions\":"
           << nic_acc.requester.transactions << ","
           << "\"nic4001_requester_useful_bytes\":"
           << nic_acc.requester.useful_bytes << ","
           << "\"rnic_memory_access_count\":" << nic.memoryAccesses().size()
           << ","
           << "\"staging_completed_ps\":" << staging_completed_ps << ","
           << "\"jct_ps\":" << output.jct_ps << ","
           << "\"invariants_valid\":true"
           << "}";
    return ThreeDeviceDmaRun{cell.str(), ledger.str()};
}

std::string renderE4AndB4DmaJson() {
    std::ostringstream obs_zero;
    obs_zero << "{"
             << "\"schema\":\"simllm-rnic-dma-observations-v1\","
             << "\"factory\":\"htsim\","
             << "\"network_abi_version\":1,"
             << "\"single_wqe\":[";
    std::ostringstream ledgers;
    ledgers << "[";
    bool first_obs = true;
    bool first_ledger = true;
    for (const DmaArm arm :
         {DmaArm::GpuDirect, DmaArm::HostBounce, DmaArm::GpuP2pDirect}) {
        for (const std::uint64_t payload :
             {UINT64_C(4096), UINT64_C(16384)}) {
            for (const std::uint16_t lanes :
                 {std::uint16_t{16}, std::uint16_t{8}}) {
                const ThreeDeviceDmaRun run =
                    runThreeDeviceDmaCell(arm, payload, lanes, 400, 0, 0);
                if (!first_obs) {
                    obs_zero << ",";
                }
                first_obs = false;
                obs_zero << run.observation_cell_json;
                if (arm == DmaArm::GpuP2pDirect) {
                    if (!first_ledger) {
                        ledgers << ",";
                    }
                    first_ledger = false;
                    ledgers << run.ledger_json;
                }
            }
        }
    }
    obs_zero << "],\"fifo\":[]}";
    ledgers << "]";

    std::ostringstream obs_rc;
    obs_rc << "{"
           << "\"schema\":\"simllm-rnic-dma-observations-v1\","
           << "\"factory\":\"htsim\","
           << "\"network_abi_version\":1,"
           << "\"single_wqe\":[";
    bool first_rc = true;
    for (const DmaArm arm : {DmaArm::HostBounce, DmaArm::GpuP2pDirect}) {
        for (const std::uint64_t payload :
             {UINT64_C(4096), UINT64_C(16384)}) {
            const ThreeDeviceDmaRun run =
                runThreeDeviceDmaCell(arm, payload, 16, 400, 25000, 2000);
            if (!first_rc) {
                obs_rc << ",";
            }
            first_rc = false;
            obs_rc << run.observation_cell_json;
        }
    }
    obs_rc << "],\"fifo\":[]}";

    std::ostringstream out;
    out << "{"
        << "\"zero_penalty_observations\":" << obs_zero.str() << ","
        << "\"rc_penalized_observations\":" << obs_rc.str() << ","
        << "\"p2p_endpoint_ledgers\":" << ledgers.str()
        << "}";
    return out.str();
}

std::string renderE5EffectiveHardwareRoutesJson() {
    auto emit_for_route = [](GpuPeerFabricRoute route, const char* sid) {
        const PcieFabricConfig cfg = buildFabricConfig(16);
        auto fabric = std::make_shared<PcieFabric>(cfg);
        auto registry = std::make_shared<VirtualHostMemory>(
            VirtualHostMemoryConfig{});
        GpuDeviceAttachments gatt;
        gatt.shared_pcie_fabric = fabric;
        gatt.shared_memory = registry;
        GpuDevice src(buildSrcGpuConfig(cfg, route), gatt);
        ObservedV1Port port(4096, 400);
        RnicDeviceAttachments natt;
        natt.shared_pcie_fabric = fabric;
        natt.shared_host_memory = registry;
        natt.network_port = &port;
        RnicDevice nic(buildNicConfig(cfg), natt);
        const RnicSessionConfigRecord rec =
            makeStructuralSessionConfigRecord(sid, "rnic-nn", nic);
        return renderRnicSessionConfigJson(rec);
    };
    std::ostringstream out;
    out << "{"
        << "\"disabled\":"
        << emit_for_route(GpuPeerFabricRoute::Disabled, "route-disabled")
        << ","
        << "\"pcie_switch_p2p\":"
        << emit_for_route(
               GpuPeerFabricRoute::PcieSwitchP2p, "route-pcie-switch-p2p")
        << ","
        << "\"dedicated_scale_up_port\":"
        << emit_for_route(
               GpuPeerFabricRoute::DedicatedScaleUpPort,
               "route-dedicated-scale-up")
        << "}";
    return out.str();
}

std::string renderB1TagWindowJson() {
    std::ostringstream out;
    out << "[";
    bool first = true;
    for (const std::uint32_t window :
         {std::uint32_t{1}, std::uint32_t{2}, std::uint32_t{64}}) {
        const PcieFabricConfig cfg =
            buildFabricConfig(16, 120000, 40000, window);
        auto fabric = std::make_shared<PcieFabric>(cfg);
        auto registry = std::make_shared<VirtualHostMemory>(
            VirtualHostMemoryConfig{});
        GpuDeviceAttachments att;
        att.shared_pcie_fabric = fabric;
        att.shared_memory = registry;
        GpuDevice src(
            buildSrcGpuConfig(cfg, GpuPeerFabricRoute::PcieSwitchP2p), att);
        GpuDevice dst(buildDstGpuConfig(cfg, {kSrcGpuOwner}), att);

        GpuFabricTransfer req;
        req.allocation_id = kDstGpuLocalAlloc;
        req.client_token = 500 + window;
        req.service_class = PcieServiceClass::PayloadRead;
        req.operation = PcieOperation::NonPostedRead;
        req.ordering = PcieOrdering::Independent;
        req.transfer_bytes = 4096;
        req.peer_device_owner_id = kDstGpuOwner;
        const GpuFabricTransferRecord rec = src.transfer(req);

        src.validateInvariants();
        dst.validateInvariants();
        fabric->validateInvariants();

        if (!first) {
            out << ",";
        }
        first = false;
        out << "{"
            << "\"max_outstanding_read_requests\":" << window << ","
            << "\"completion_ready_at_ps\":"
            << required(rec.completion_ready_at_ps, "completion_ready_at_ps")
            << ","
            << "\"completed_at_ps\":" << rec.completed_at_ps << ","
            << "\"outstanding_read_wait_ps\":" << rec.outstanding_read_wait_ps
            << "}";
    }
    out << "]";
    return out.str();
}

std::string renderB2PathPenaltiesJson() {
    struct PenaltyArm {
        const char* name;
        Picoseconds switch_ps;
        Picoseconds acs_ps;
    };
    const std::vector<PenaltyArm> arms{
        {"base", 0, 0},
        {"base_plus_switch", 80000, 0},
        {"base_plus_switch_plus_acs", 80000, 150000},
    };
    std::ostringstream out;
    out << "[";
    bool first = true;
    for (const PenaltyArm& arm : arms) {
        const PcieFabricConfig pw_cfg = buildFabricConfig(
            16, 120000, 40000, 64, arm.switch_ps, arm.acs_ps, 0);
        auto pw_fab = std::make_shared<PcieFabric>(pw_cfg);
        auto pw_reg = std::make_shared<VirtualHostMemory>(
            VirtualHostMemoryConfig{});
        GpuDeviceAttachments pw_att{pw_fab, pw_reg};
        GpuDevice pw_src(
            buildSrcGpuConfig(pw_cfg, GpuPeerFabricRoute::PcieSwitchP2p),
            pw_att);
        GpuDevice pw_dst(buildDstGpuConfig(pw_cfg, {kSrcGpuOwner}), pw_att);
        GpuFabricTransfer pw_req;
        pw_req.allocation_id = kDstGpuLocalAlloc;
        pw_req.client_token = 601;
        pw_req.service_class = PcieServiceClass::PayloadWrite;
        pw_req.operation = PcieOperation::PostedWrite;
        pw_req.ordering = PcieOrdering::Independent;
        pw_req.transfer_bytes = 4096;
        pw_req.peer_device_owner_id = kDstGpuOwner;
        const GpuFabricTransferRecord pw_rec = pw_src.transfer(pw_req);
        const PcieClassAccounting pw_acc =
            pw_fab->accounting(PcieServiceClass::PayloadWrite);

        auto rd_fab = std::make_shared<PcieFabric>(pw_cfg);
        auto rd_reg = std::make_shared<VirtualHostMemory>(
            VirtualHostMemoryConfig{});
        GpuDeviceAttachments rd_att{rd_fab, rd_reg};
        GpuDevice rd_src(
            buildSrcGpuConfig(pw_cfg, GpuPeerFabricRoute::PcieSwitchP2p),
            rd_att);
        GpuDevice rd_dst(buildDstGpuConfig(pw_cfg, {kSrcGpuOwner}), rd_att);
        GpuFabricTransfer rd_req = pw_req;
        rd_req.service_class = PcieServiceClass::PayloadRead;
        rd_req.operation = PcieOperation::NonPostedRead;
        const GpuFabricTransferRecord rd_rec = rd_src.transfer(rd_req);
        const PcieClassAccounting rd_acc =
            rd_fab->accounting(PcieServiceClass::PayloadRead);

        if (!first) {
            out << ",";
        }
        first = false;
        out << "{"
            << "\"arm\":\"" << arm.name << "\","
            << "\"posted_write_completed_ps\":" << pw_rec.completed_at_ps
            << ","
            << "\"posted_write_switch_occurrences\":"
            << pw_acc.path_profiles.switch_path.occurrences << ","
            << "\"posted_write_acs_occurrences\":"
            << pw_acc.path_profiles.acs.occurrences << ","
            << "\"nonposted_read_completed_ps\":" << rd_rec.completed_at_ps
            << ","
            << "\"nonposted_read_switch_occurrences\":"
            << rd_acc.path_profiles.switch_path.occurrences << ","
            << "\"nonposted_read_acs_occurrences\":"
            << rd_acc.path_profiles.acs.occurrences
            << "}";
    }
    out << "]";
    return out.str();
}

std::string renderB3ContentionJson() {
    auto run_arm = [](bool with_p2p) {
        const PcieFabricConfig cfg = buildFabricConfig(16);
        auto fabric = std::make_shared<PcieFabric>(cfg);
        auto registry = std::make_shared<VirtualHostMemory>(
            VirtualHostMemoryConfig{});
        GpuDeviceAttachments gatt{fabric, registry};
        GpuDevice src(
            buildSrcGpuConfig(cfg, GpuPeerFabricRoute::PcieSwitchP2p), gatt);
        GpuDevice dst(
            buildDstGpuConfig(cfg, {kNicOwner, kSrcGpuOwner}), gatt);
        ObservedV1Port port(4096, 400);
        RnicDeviceAttachments natt;
        natt.shared_pcie_fabric = fabric;
        natt.shared_host_memory = registry;
        natt.network_port = &port;
        RnicDevice nic(buildNicConfig(cfg), natt);

        Picoseconds p2p_done_ps = 0;
        if (with_p2p) {
            GpuFabricTransfer p2p;
            p2p.allocation_id = kDstGpuLocalAlloc;
            p2p.client_token = 701;
            p2p.service_class = PcieServiceClass::PayloadWrite;
            p2p.operation = PcieOperation::PostedWrite;
            p2p.ordering = PcieOrdering::Independent;
            p2p.transfer_bytes = 16384;
            p2p.peer_device_owner_id = kDstGpuOwner;
            p2p.submitted_at_ps = 0;
            p2p_done_ps = src.transfer(p2p).completed_at_ps;
        }

        WorkRequest wr;
        wr.wr_id = 8001;
        wr.flow_id = 21;
        wr.flow_tag = 3;
        wr.destination = 1;
        wr.payload_bytes = 4096;
        wr.opcode = WqeOpcode::Send;
        wr.signaled = true;
        WorkRequestDataMemory data;
        data.allocation_id = kNicDataAllocation;
        data.mkey = kNicMkey;
        wr.data_memory = data;
        nic.postSend(wr, 1000);
        nic.ringDoorbell(1000);
        const DrivenCellOutput out = driveComposedDmaCell(nic, port, 1000);
        nic.validateInvariants();
        fabric->validateInvariants();
        return std::make_tuple(
            p2p_done_ps,
            out.jct_ps,
            fabric->totalAccounting().waits.link_queue_ps);
    };
    const auto isolated = run_arm(false);
    const auto contended = run_arm(true);
    std::ostringstream out;
    out << "{"
        << "\"isolated_wqe_completed_ps\":" << std::get<1>(isolated) << ","
        << "\"isolated_link_queue_wait_ps\":" << std::get<2>(isolated) << ","
        << "\"contended_p2p_completed_ps\":" << std::get<0>(contended) << ","
        << "\"contended_wqe_completed_ps\":" << std::get<1>(contended) << ","
        << "\"contended_link_queue_wait_ps\":" << std::get<2>(contended)
        << "}";
    return out.str();
}

std::string renderRefusalControlsJson() {
    const PcieFabricConfig cfg = buildFabricConfig(16);
    auto fabric = std::make_shared<PcieFabric>(cfg);
    auto registry = std::make_shared<VirtualHostMemory>(
        VirtualHostMemoryConfig{});
    GpuDeviceAttachments att{fabric, registry};

    GpuDevice disabled_gpu(
        buildSrcGpuConfig(cfg, GpuPeerFabricRoute::Disabled), att);

    GpuDeviceConfig scale_cfg =
        buildSrcGpuConfig(cfg, GpuPeerFabricRoute::DedicatedScaleUpPort);
    scale_cfg.identity.gpu_id = 3;
    scale_cfg.identity.requester_id = kSrcGpuRequester + 10;
    scale_cfg.fabric.endpoint_id = 4004;
    scale_cfg.fabric.ordering_domain = 33;
    scale_cfg.memory.device_owner_id = 950;
    scale_cfg.memory.allocations = {
        makeAllocation(
            42,
            950,
            HostMemoryObjectKind::DataRegion,
            HostMemoryOwnerKind::MemoryRegion,
            601,
            PcieEndpointKind::GpuMemory,
            kGpuPathId,
            UINT64_C(0x520000000),
            UINT64_C(0x620000000),
            1,
            16,
            kRegionBytes,
            601),
    };
    GpuDevice scale_up_gpu(scale_cfg, att);

    GpuDeviceConfig p2p_cfg =
        buildSrcGpuConfig(cfg, GpuPeerFabricRoute::PcieSwitchP2p);
    p2p_cfg.identity.gpu_id = 4;
    p2p_cfg.identity.requester_id = kSrcGpuRequester + 11;
    p2p_cfg.fabric.endpoint_id = 4005;
    p2p_cfg.fabric.ordering_domain = 34;
    p2p_cfg.memory.device_owner_id = 960;
    p2p_cfg.memory.allocations = {
        makeAllocation(
            43,
            960,
            HostMemoryObjectKind::DataRegion,
            HostMemoryOwnerKind::MemoryRegion,
            602,
            PcieEndpointKind::GpuMemory,
            kGpuPathId,
            UINT64_C(0x540000000),
            UINT64_C(0x640000000),
            1,
            16,
            kRegionBytes,
            602),
    };
    GpuDevice p2p_gpu(p2p_cfg, att);

    GpuDevice dst_granted(
        buildDstGpuConfig(cfg, {kSrcGpuOwner, 950, 960}), att);

    GpuDeviceConfig ungranted_cfg = buildDstGpuConfig(cfg, {});
    ungranted_cfg.identity.gpu_id = 5;
    ungranted_cfg.identity.requester_id = kDstGpuRequester + 10;
    ungranted_cfg.fabric.endpoint_id = 4006;
    ungranted_cfg.fabric.ordering_domain = 35;
    ungranted_cfg.memory.device_owner_id = 970;
    ungranted_cfg.memory.allocations = {
        makeAllocation(
            44,
            970,
            HostMemoryObjectKind::DataRegion,
            HostMemoryOwnerKind::MemoryRegion,
            603,
            PcieEndpointKind::GpuMemory,
            kGpuPathId,
            UINT64_C(0x740000000),
            UINT64_C(0x840000000),
            1,
            16,
            kRegionBytes,
            603),
    };
    GpuDevice dst_ungranted(ungranted_cfg, att);

    // Unattributed external allocation in VirtualHostMemory (endpoint_id == 0).
    HostMemoryAllocation unattr_alloc = makeAllocation(
        45,
        980,
        HostMemoryObjectKind::DataRegion,
        HostMemoryOwnerKind::MemoryRegion,
        888,
        PcieEndpointKind::GpuMemory,
        kGpuPathId,
        UINT64_C(0xb00000000),
        UINT64_C(0xc00000000),
        1,
        16,
        kRegionBytes,
        888);
    registry->commit(registry->planRegistrations({unattr_alloc}, 0));

    const std::uint64_t gen_before = fabric->generation();
    const std::uint64_t reg_gen_before = registry->generation();
    const std::uint64_t tx_before = fabric->totalAccounting().transactions;

    auto make_peer_req = [](std::uint64_t alloc_id, std::uint64_t peer_owner) {
        GpuFabricTransfer req;
        req.allocation_id = alloc_id;
        req.client_token = 900;
        req.service_class = PcieServiceClass::PayloadWrite;
        req.operation = PcieOperation::PostedWrite;
        req.ordering = PcieOrdering::Independent;
        req.transfer_bytes = 4096;
        req.peer_device_owner_id = peer_owner;
        return req;
    };

    bool r1_disabled = false;
    try {
        (void)disabled_gpu.transfer(
            make_peer_req(kDstGpuLocalAlloc, kDstGpuOwner));
    } catch (const std::invalid_argument&) {
        r1_disabled = true;
    }

    bool r2_scale_up = false;
    std::string r2_msg;
    try {
        (void)scale_up_gpu.transfer(
            make_peer_req(kDstGpuLocalAlloc, kDstGpuOwner));
    } catch (const std::invalid_argument& err) {
        r2_msg = err.what();
        r2_scale_up = (r2_msg.find("COMP-34") != std::string::npos)
            && (r2_msg.find("COMP-35") != std::string::npos);
    }

    bool r3_self_zero = false;
    bool r3_self_named = false;
    try {
        (void)p2p_gpu.transfer(make_peer_req(43, 0));
    } catch (const std::invalid_argument&) {
        r3_self_zero = true;
    }
    try {
        (void)p2p_gpu.transfer(make_peer_req(43, 960));
    } catch (const std::invalid_argument&) {
        r3_self_named = true;
    }

    bool r4_ungranted = false;
    try {
        (void)p2p_gpu.transfer(make_peer_req(44, 970));
    } catch (const std::invalid_argument&) {
        r4_ungranted = true;
    }

    bool r5_unattr_owner = false;
    try {
        (void)p2p_gpu.transfer(make_peer_req(45, 980));
    } catch (const std::invalid_argument&) {
        r5_unattr_owner = true;
    }

    bool r6_host_store = false;
    bool r6_host_path = false;
    bool r6_mmio_path = false;
    {
        PcieTransactionRequest store_req;
        store_req.client_id = kSrcGpuRequester;
        store_req.service_class = PcieServiceClass::UarDoorbell;
        store_req.operation = PcieOperation::HostStore;
        store_req.request_direction = PcieDirection::DeviceToDevice;
        store_req.ordering = PcieOrdering::Independent;
        store_req.path_id = kGpuPathId;
        store_req.useful_bytes = 8;
        store_req.transfer_bytes = 8;
        try {
            (void)fabric->submit(
                store_req,
                PcieEndpointAttribution{4005, kDstGpuEndpoint});
        } catch (const std::invalid_argument&) {
            r6_host_store = true;
        }

        PcieTransactionRequest host_path_req = store_req;
        host_path_req.service_class = PcieServiceClass::PayloadWrite;
        host_path_req.operation = PcieOperation::PostedWrite;
        host_path_req.path_id = kHostPathId;
        try {
            (void)fabric->submit(
                host_path_req,
                PcieEndpointAttribution{4005, kDstGpuEndpoint});
        } catch (const std::invalid_argument&) {
            r6_host_path = true;
        }

        PcieTransactionRequest mmio_path_req = host_path_req;
        mmio_path_req.path_id = kMmioPathId;
        try {
            (void)fabric->submit(
                mmio_path_req,
                PcieEndpointAttribution{4005, kDstGpuEndpoint});
        } catch (const std::invalid_argument&) {
            r6_mmio_path = true;
        }
    }

    bool r7_unattributed = false;
    bool r7_host_completer = false;
    bool r7_host_requester = false;
    {
        PcieTransactionRequest d2d_req;
        d2d_req.client_id = kSrcGpuRequester;
        d2d_req.service_class = PcieServiceClass::PayloadWrite;
        d2d_req.operation = PcieOperation::PostedWrite;
        d2d_req.request_direction = PcieDirection::DeviceToDevice;
        d2d_req.ordering = PcieOrdering::Independent;
        d2d_req.path_id = kGpuPathId;
        d2d_req.useful_bytes = 256;
        d2d_req.transfer_bytes = 256;
        try {
            (void)fabric->submit(d2d_req);
        } catch (const std::invalid_argument&) {
            r7_unattributed = true;
        }
        try {
            (void)fabric->submit(
                d2d_req, PcieEndpointAttribution{4005, kHostEndpoint});
        } catch (const std::invalid_argument&) {
            r7_host_completer = true;
        }
        try {
            (void)fabric->submit(
                d2d_req, PcieEndpointAttribution{kHostEndpoint, 4005});
        } catch (const std::invalid_argument&) {
            r7_host_requester = true;
        }
    }

    const bool transactional_unchanged =
        (fabric->generation() == gen_before)
        && (registry->generation() == reg_gen_before)
        && (fabric->totalAccounting().transactions == tx_before)
        && (fabric->attributedRequesterTransactions() == 0)
        && disabled_gpu.transferRecords().empty()
        && scale_up_gpu.transferRecords().empty()
        && p2p_gpu.transferRecords().empty();

    // Separate R5 check for detached peer GPU completer after destructor teardown.
    bool r5_detached_peer = false;
    bool r5_detached_unchanged = false;
    {
        auto fab2 = std::make_shared<PcieFabric>(cfg);
        auto reg2 = std::make_shared<VirtualHostMemory>(
            VirtualHostMemoryConfig{});
        GpuDeviceAttachments att2{fab2, reg2};
        GpuDevice src2(
            buildSrcGpuConfig(cfg, GpuPeerFabricRoute::PcieSwitchP2p), att2);
        {
            GpuDevice ephemeral_dst(
                buildDstGpuConfig(cfg, {kSrcGpuOwner}), att2);
            ephemeral_dst.validateInvariants();
        }
        const std::uint64_t g2_before = fab2->generation();
        try {
            (void)src2.transfer(
                make_peer_req(kDstGpuLocalAlloc, kDstGpuOwner));
        } catch (const std::exception&) {
            r5_detached_peer = true;
        }
        r5_detached_unchanged =
            (fab2->generation() == g2_before)
            && src2.transferRecords().empty();
    }

    std::ostringstream out;
    out << "{"
        << "\"R1_default_disabled_peer_route\":"
        << (r1_disabled ? "true" : "false") << ","
        << "\"R2_dedicated_scale_up_port_route\":"
        << (r2_scale_up ? "true" : "false") << ","
        << "\"R3_self_device_local_transfer\":"
        << ((r3_self_zero && r3_self_named) ? "true" : "false") << ","
        << "\"R4_ungranted_peer_gpu_region\":"
        << (r4_ungranted ? "true" : "false") << ","
        << "\"R5_detached_or_unattributed_peer_completer\":"
        << ((r5_unattr_owner && r5_detached_peer && r5_detached_unchanged)
                ? "true"
                : "false")
        << ","
        << "\"R6_device_to_device_bad_op_or_path\":"
        << ((r6_host_store && r6_host_path && r6_mmio_path) ? "true" : "false")
        << ","
        << "\"R7_device_to_device_unattributed_or_host\":"
        << ((r7_unattributed && r7_host_completer && r7_host_requester)
                ? "true"
                : "false")
        << ","
        << "\"transactional_state_unchanged\":"
        << (transactional_unchanged ? "true" : "false")
        << "}";
    return out.str();
}

void writeProbeJson(const std::string& out_path) {
    std::ostringstream doc;
    doc << "{"
        << "\"schema\":\"simllm-rnic-gpu-peer-fabric-probe-v1\","
        << "\"e1_posted_write\":" << renderE1PostedWriteJson() << ","
        << "\"e2_nonposted_read\":" << renderE2NonPostedReadJson() << ","
        << "\"e4_and_b4_dma\":" << renderE4AndB4DmaJson() << ","
        << "\"e5_effective_hardware_routes\":"
        << renderE5EffectiveHardwareRoutesJson() << ","
        << "\"b1_tag_window\":" << renderB1TagWindowJson() << ","
        << "\"b2_path_penalties\":" << renderB2PathPenaltiesJson() << ","
        << "\"b3_contention\":" << renderB3ContentionJson() << ","
        << "\"refusal_controls\":" << renderRefusalControlsJson()
        << "}\n";

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open output path: " + out_path);
    }
    out << doc.str();
    out.flush();
    if (!out) {
        throw std::runtime_error("failed writing probe output: " + out_path);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string out_path;
        for (int idx = 1; idx < argc; ++idx) {
            const std::string arg = argv[idx];
            if (arg == "--out" && idx + 1 < argc) {
                out_path = argv[++idx];
            } else {
                std::cerr << "unknown argument: " << arg << '\n';
                return 2;
            }
        }
        if (out_path.empty()) {
            std::cerr << "usage: simllm_rnic_gpu_peer_fabric_probe --out <path>\n";
            return 2;
        }
        writeProbeJson(out_path);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "gpu_peer_fabric_probe failed: " << error.what() << '\n';
        return 1;
    }
}
