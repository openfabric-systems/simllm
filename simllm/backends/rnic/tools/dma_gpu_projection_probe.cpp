#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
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

namespace {

using simllm::rnic::CompletionEntry;
using simllm::rnic::CompletionStatus;
using simllm::rnic::GpuDevice;
using simllm::rnic::GpuDeviceAttachments;
using simllm::rnic::GpuDeviceConfig;
using simllm::rnic::GpuFabricTransfer;
using simllm::rnic::GpuFabricTransferRecord;
using simllm::rnic::HostMemoryAccessRecord;
using simllm::rnic::HostMemoryAllocation;
using simllm::rnic::HostMemoryObjectKind;
using simllm::rnic::HostMemoryOwnerKind;
using simllm::rnic::NetworkEvent;
using simllm::rnic::NetworkEventKind;
using simllm::rnic::NetworkPacketKind;
using simllm::rnic::NetworkPort;
using simllm::rnic::NetworkPortCapabilities;
using simllm::rnic::NetworkSubmitResult;
using simllm::rnic::NetworkSubmitStatus;
using simllm::rnic::NetworkToken;
using simllm::rnic::NetworkTxDescriptor;
using simllm::rnic::PcieClassAccounting;
using simllm::rnic::PcieDeviceKind;
using simllm::rnic::PcieDirection;
using simllm::rnic::PcieEndpointAccounting;
using simllm::rnic::PcieEndpointId;
using simllm::rnic::PcieEndpointKind;
using simllm::rnic::PcieFabric;
using simllm::rnic::PcieFabricConfig;
using simllm::rnic::PcieOperation;
using simllm::rnic::PcieOrdering;
using simllm::rnic::PciePathConfig;
using simllm::rnic::PcieServiceClass;
using simllm::rnic::PcieTransactionRequest;
using simllm::rnic::Picoseconds;
using simllm::rnic::RnicDevice;
using simllm::rnic::RnicDeviceAttachments;
using simllm::rnic::RnicDeviceConfig;
using simllm::rnic::VirtualHostMemory;
using simllm::rnic::VirtualHostMemoryConfig;
using simllm::rnic::WorkQueueConfig;
using simllm::rnic::WorkRequest;
using simllm::rnic::WorkRequestDataMemory;
using simllm::rnic::WqeId;
using simllm::rnic::WqeOpcode;
using simllm::rnic::WqeRecord;
using simllm::rnic::kNetworkPortAbiVersionV1;
using simllm::rnic::kNetworkPortAbiVersionV2;
using simllm::rnic::toString;

constexpr PcieEndpointId kHostEndpoint = 4000;
constexpr PcieEndpointId kNicEndpoint = 4001;
constexpr PcieEndpointId kGpuEndpoint = 4002;
constexpr std::uint64_t kNicOwner = 920;
constexpr std::uint64_t kGpuOwner = 930;
constexpr std::uint64_t kGpuOrderingDomain = 31;
constexpr std::uint64_t kSharedNamespace = 10;
constexpr std::uint32_t kQpn = 19;
constexpr std::uint64_t kSqId = 201;
constexpr std::uint64_t kRqId = 202;
constexpr std::uint64_t kCqId = 203;
constexpr std::uint32_t kNicMkey = 177;
constexpr std::uint32_t kPeerMkey = 511;
constexpr std::uint64_t kQpcAllocation = 21;
constexpr std::uint64_t kSqAllocation = 22;
constexpr std::uint64_t kRqAllocation = 23;
constexpr std::uint64_t kCqAllocation = 24;
constexpr std::uint64_t kDoorbellAllocation = 25;
constexpr std::uint64_t kNicDataAllocation = 26;
constexpr std::uint64_t kPeerAllocation = 40;
constexpr std::uint32_t kRnicRequester = 9100;
constexpr std::uint32_t kGpuRequester = 9200;
constexpr std::uint64_t kPeerRegionBytes = 65536;
constexpr std::uint32_t kGpuPathId = 3;
constexpr std::uint32_t kHostPathId = 2;

enum class Arm {
    HostBounce,
    GpuDirect,
};

const char* armName(Arm arm) {
    return arm == Arm::HostBounce ? "host_bounce" : "gpu_direct";
}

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

const char* packetKindName(NetworkPacketKind kind) {
    switch (kind) {
    case NetworkPacketKind::Data:
        return "data";
    case NetworkPacketKind::Retransmission:
        return "retransmission";
    case NetworkPacketKind::Ack:
        return "ack";
    case NetworkPacketKind::Nak:
        return "nak";
    case NetworkPacketKind::Cnp:
        return "cnp";
    case NetworkPacketKind::Pfc:
        return "pfc";
    case NetworkPacketKind::OtherControl:
        return "other_control";
    }
    throw std::logic_error("unknown packet kind");
}

const char* packetEventKindName(NetworkEventKind kind) {
    switch (kind) {
    case NetworkEventKind::PacketTxStarted:
        return "packet_tx_started";
    case NetworkEventKind::PacketTxFinished:
        return "packet_tx_finished";
    case NetworkEventKind::PacketRxArrived:
        return "packet_rx_arrived";
    case NetworkEventKind::Delivered:
        return "delivered";
    case NetworkEventKind::Dropped:
        return "dropped";
    default:
        break;
    }
    throw std::logic_error("unsupported packet event kind");
}

PcieFabricConfig fabricConfig(
    std::uint16_t lane_count,
    PcieEndpointId host_endpoint_id) {
    PcieFabricConfig config = simllm::rnic::defaultPcieFabricConfig();
    config.lane_count = lane_count;
    config.host_endpoint_id = host_endpoint_id;
    PciePathConfig gpu_path;
    gpu_path.path_id = kGpuPathId;
    gpu_path.endpoint = PcieEndpointKind::GpuMemory;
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

RnicDeviceConfig nicConfig(
    std::uint16_t lane_count,
    PcieEndpointId host_endpoint_id,
    PcieEndpointId nic_endpoint_id,
    std::uint32_t abi_version,
    std::uint64_t link_rate_gbps) {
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
    config.dma.fabric = fabricConfig(lane_count, host_endpoint_id);
    config.dma.shared_ordering_domain_namespace = kSharedNamespace;
    config.dma.fabric_endpoint_id = nic_endpoint_id;
    config.network.enabled = true;
    config.network.abi_version = abi_version;
    if (abi_version == kNetworkPortAbiVersionV2) {
        config.network.packetization.enabled = true;
        config.network.packetization.mtu_bytes = 4096;
        config.network.packetization.wire_header_bytes = 64;
        config.network.packetization.wire_bps_per_qp =
            link_rate_gbps * UINT64_C(1000000000);
    }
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
            kPeerRegionBytes,
            kNicMkey),
    };
    config.submission.producer_id = 7101;
    config.submission.cq_consumer_id = 8101;
    config.submission.rnic_requester_id = kRnicRequester;
    return config;
}

GpuDeviceConfig gpuConfig(std::uint16_t lane_count, Arm arm) {
    constexpr std::uint64_t virtual_base = UINT64_C(0x500000000);
    constexpr std::uint64_t physical_base = UINT64_C(0x600000000);
    const bool direct = arm == Arm::GpuDirect;
    GpuDeviceConfig config;
    config.identity.gpu_id = 1;
    config.identity.requester_id = kGpuRequester;
    config.fabric.enabled = true;
    config.fabric.fabric = fabricConfig(lane_count, kHostEndpoint);
    config.fabric.endpoint_id = kGpuEndpoint;
    config.fabric.ordering_domain = kGpuOrderingDomain;
    config.memory.enabled = true;
    config.memory.device_owner_id = kGpuOwner;
    config.memory.allocations = {
        makeAllocation(
            kPeerAllocation,
            kGpuOwner,
            HostMemoryObjectKind::DataRegion,
            HostMemoryOwnerKind::MemoryRegion,
            kPeerMkey,
            direct ? PcieEndpointKind::GpuMemory
                   : PcieEndpointKind::HostPinnedMemory,
            direct ? kGpuPathId : kHostPathId,
            virtual_base,
            physical_base,
            1,
            16,
            kPeerRegionBytes,
            kPeerMkey),
    };
    config.memory.peer_read_grants = {kNicOwner};
    return config;
}

WorkRequest peerWorkRequest(
    std::size_t ordinal,
    std::uint64_t payload_bytes) {
    WorkRequest request;
    request.wr_id = 7001 + ordinal;
    request.flow_id = 11 + ordinal;
    request.flow_tag = 3;
    request.destination = 1;
    request.payload_bytes = payload_bytes;
    request.opcode = WqeOpcode::Send;
    request.signaled = true;
    WorkRequestDataMemory data;
    data.allocation_id = kPeerAllocation;
    data.mkey = kPeerMkey;
    data.allocation_offset_bytes = ordinal * payload_bytes;
    data.peer_device_owner_id = kGpuOwner;
    request.data_memory = data;
    return request;
}

GpuFabricTransfer stagingTransfer(
    std::uint64_t payload_bytes,
    std::uint64_t offset_bytes = 0) {
    GpuFabricTransfer transfer;
    transfer.allocation_id = kPeerAllocation;
    transfer.client_token = 91;
    transfer.service_class = PcieServiceClass::PayloadWrite;
    transfer.operation = PcieOperation::PostedWrite;
    transfer.ordering = PcieOrdering::Independent;
    transfer.allocation_offset_bytes = offset_bytes;
    transfer.transfer_bytes = payload_bytes;
    transfer.submitted_at_ps = 0;
    return transfer;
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

struct RecordedPacketEvent {
    NetworkToken attempt_token{0};
    WqeId wqe_id{0};
    NetworkEventKind kind{NetworkEventKind::PacketTxStarted};
    Picoseconds event_time_ps{0};
    std::uint32_t packet_index{0};
    std::uint32_t transmission_attempt{0};
    std::uint64_t payload_offset_bytes{0};
    std::uint64_t payload_bytes{0};
    std::uint64_t wire_bytes{0};
    NetworkPacketKind packet_kind{NetworkPacketKind::Data};
};

class ObservedV2Port final : public NetworkPort {
public:
    explicit ObservedV2Port(std::uint64_t link_rate_gbps)
        : inner_(makeConfig(link_rate_gbps)) {}

    NetworkPortCapabilities capabilities() const noexcept override {
        return inner_.capabilities();
    }

    NetworkSubmitResult trySubmit(
        const NetworkTxDescriptor& descriptor,
        Picoseconds now_ps) override {
        NetworkSubmitResult result = inner_.trySubmit(descriptor, now_ps);
        if (result.status == NetworkSubmitStatus::Accepted) {
            const std::uint32_t packet_index = descriptor.extent_index;
            std::uint64_t& cursor = payload_cursor_[descriptor.wqe_id];
            const std::uint64_t payload_offset = cursor;
            if (descriptor.transmission_attempt == 0) {
                cursor += descriptor.payload_bytes;
            }
            const NetworkPacketKind packet_kind =
                descriptor.transmission_attempt == 0
                ? NetworkPacketKind::Data
                : NetworkPacketKind::Retransmission;
            AttemptMeta meta{
                descriptor.wqe_id,
                packet_index,
                descriptor.transmission_attempt,
                payload_offset,
                descriptor.payload_bytes,
                packet_kind,
            };
            attempts_.emplace(result.token, meta);
            events_.push_back(RecordedPacketEvent{
                UINT64_C(1000000) + result.token,
                descriptor.wqe_id,
                NetworkEventKind::PacketTxStarted,
                now_ps,
                packet_index,
                descriptor.transmission_attempt,
                payload_offset,
                descriptor.payload_bytes,
                descriptor.payload_bytes + 64,
                packet_kind,
            });
        }
        return result;
    }

    std::optional<Picoseconds> nextEventTime() const {
        return inner_.nextEventTime();
    }

    std::vector<NetworkEvent> takeDue(Picoseconds now_ps) {
        std::vector<NetworkEvent> due = inner_.takeDue(now_ps);
        for (const NetworkEvent& ev : due) {
            const AttemptMeta& meta = attempts_.at(ev.token);
            events_.push_back(RecordedPacketEvent{
                UINT64_C(1000000) + ev.token,
                meta.wqe_id,
                ev.kind,
                ev.event_time_ps,
                meta.packet_index,
                meta.transmission_attempt,
                meta.payload_offset_bytes,
                meta.payload_bytes,
                meta.payload_bytes + 64,
                meta.packet_kind,
            });
        }
        return due;
    }

    const std::vector<RecordedPacketEvent>& events() const noexcept {
        return events_;
    }

private:
    struct AttemptMeta {
        WqeId wqe_id{0};
        std::uint32_t packet_index{0};
        std::uint32_t transmission_attempt{0};
        std::uint64_t payload_offset_bytes{0};
        std::uint64_t payload_bytes{0};
        NetworkPacketKind packet_kind{NetworkPacketKind::Data};
    };

    static simllm::rnic::testing::FakeV2NetworkConfig makeConfig(
        std::uint64_t link_rate_gbps) {
        simllm::rnic::testing::FakeV2NetworkConfig cfg;
        cfg.link_bps = link_rate_gbps * UINT64_C(1000000000);
        cfg.one_way_latency_ps = 0;
        cfg.capacity = 4096;
        return cfg;
    }

    simllm::rnic::testing::FakeV2NetworkPort inner_;
    std::map<WqeId, std::uint64_t> payload_cursor_;
    std::map<NetworkToken, AttemptMeta> attempts_;
    std::vector<RecordedPacketEvent> events_;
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

template <typename PortType>
DrivenCellOutput driveComposedDmaCell(
    RnicDevice& nic,
    PortType& port,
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

std::string renderCellJson(
    Arm arm,
    std::uint64_t payload_bytes,
    std::uint16_t lane_count,
    std::uint64_t link_rate_gbps,
    std::size_t wqe_count,
    std::uint32_t abi_version) {
    auto fabric = std::make_shared<PcieFabric>(
        fabricConfig(lane_count, kHostEndpoint));
    auto registry = std::make_shared<VirtualHostMemory>(
        VirtualHostMemoryConfig{});
    GpuDeviceAttachments gpu_attachments;
    gpu_attachments.shared_pcie_fabric = fabric;
    gpu_attachments.shared_memory = registry;
    GpuDevice gpu(gpuConfig(lane_count, arm), gpu_attachments);

    std::unique_ptr<ObservedV1Port> v1_port;
    std::unique_ptr<ObservedV2Port> v2_port;
    RnicDeviceAttachments nic_attachments;
    nic_attachments.shared_pcie_fabric = fabric;
    nic_attachments.shared_host_memory = registry;
    if (abi_version == kNetworkPortAbiVersionV1) {
        v1_port = std::make_unique<ObservedV1Port>(
            payload_bytes, link_rate_gbps);
        nic_attachments.network_port = v1_port.get();
    } else {
        v2_port = std::make_unique<ObservedV2Port>(link_rate_gbps);
        nic_attachments.network_port = v2_port.get();
    }
    RnicDevice nic(
        nicConfig(
            lane_count,
            kHostEndpoint,
            kNicEndpoint,
            abi_version,
            link_rate_gbps),
        nic_attachments);

    Picoseconds post_at_ps = 0;
    std::size_t staging_transfers = 0;
    Picoseconds staging_completed_ps = 0;
    std::uint64_t staging_link_bytes = 0;
    if (arm == Arm::HostBounce) {
        for (std::size_t ordinal = 0; ordinal < wqe_count; ++ordinal) {
            GpuFabricTransfer transfer = stagingTransfer(
                payload_bytes, ordinal * payload_bytes);
            transfer.submitted_at_ps = post_at_ps;
            const GpuFabricTransferRecord staged = gpu.transfer(transfer);
            ++staging_transfers;
            staging_completed_ps = staged.completed_at_ps;
            staging_link_bytes += staged.modeled_link_bytes;
            post_at_ps = staged.completed_at_ps;
        }
    }

    for (std::size_t ordinal = 0; ordinal < wqe_count; ++ordinal) {
        nic.postSend(peerWorkRequest(ordinal, payload_bytes), post_at_ps);
    }
    nic.ringDoorbell(post_at_ps);

    DrivenCellOutput output = (abi_version == kNetworkPortAbiVersionV1)
        ? driveComposedDmaCell(nic, *v1_port, post_at_ps)
        : driveComposedDmaCell(nic, *v2_port, post_at_ps);

    nic.validateInvariants();
    gpu.validateInvariants();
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
    const PcieEndpointAccounting gpu_acc =
        fabric->endpointAccounting(kGpuEndpoint);
    const PcieEndpointAccounting nic_acc =
        fabric->endpointAccounting(kNicEndpoint);
    const PcieEndpointAccounting host_acc =
        fabric->endpointAccounting(kHostEndpoint);

    std::ostringstream json;
    json << "{"
         << "\"cell_family\":\"dma\","
         << "\"payload_bytes\":" << payload_bytes << ","
         << "\"link_rate_gbps\":" << link_rate_gbps << ","
         << "\"doorbell_service_ps\":0,"
         << "\"authority\":{"
         << "\"mode\":\"structural\","
         << "\"native_session_constructed\":1,"
         << "\"native_posts\":" << wqe_count << ","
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
         << "\"has_pending_physical_work\":"
         << (nic.hasPendingPhysicalWork() ? "true" : "false") << ","
         << "\"occupied_sq_entries\":" << nic.occupiedSqEntries() << ","
         << "\"completion_queue_depth\":" << nic.completionQueueDepth() << ","
         << "\"unpublished_wqes\":" << nic.unpublishedWqeCount() << ","
         << "\"fatal\":" << (nic.fatal() ? "true" : "false")
         << "},"
         << "\"dma_evidence\":{"
         << "\"arm\":\"" << armName(arm) << "\","
         << "\"lane_count\":" << lane_count << ","
         << "\"host_endpoint_id\":" << kHostEndpoint << ","
         << "\"nic_endpoint_id\":" << kNicEndpoint << ","
         << "\"gpu_endpoint_id\":" << kGpuEndpoint << ","
         << "\"payload_completer_endpoint_id\":" << payload_completer << ","
         << "\"payload_completer_kind\":\"" << toString(completer_kind) << "\","
         << "\"staging_transfers\":" << staging_transfers << ","
         << "\"staging_completed_ps\":" << staging_completed_ps << ","
         << "\"staging_link_bytes\":" << staging_link_bytes << ","
         << "\"pcie_transactions\":" << fabric->totalAccounting().transactions
         << ","
         << "\"gpu_completer_useful_bytes\":"
         << gpu_acc.completer.useful_bytes << ","
         << "\"gpu_requester_useful_bytes\":"
         << gpu_acc.requester.useful_bytes << ","
         << "\"nic_requester_useful_bytes\":"
         << nic_acc.requester.useful_bytes << ","
         << "\"host_completer_useful_bytes\":"
         << host_acc.completer.useful_bytes << ","
         << "\"attributed_requester_transactions\":"
         << fabric->attributedRequesterTransactions() << ","
         << "\"attributed_completer_transactions\":"
         << fabric->attributedCompleterTransactions()
         << "},";

    // Port block.
    json << "\"port\":{\"issued\":[";
    const std::vector<WqeRecord>& records = nic.records();
    if (abi_version == kNetworkPortAbiVersionV1) {
        const auto& issued = v1_port->issued();
        for (std::size_t idx = 0; idx < issued.size(); ++idx) {
            if (idx != 0) {
                json << ",";
            }
            json << "{\"token\":" << issued[idx].token
                 << ",\"wqe_id\":" << issued[idx].wqe_id
                 << ",\"accepted_at_ps\":" << issued[idx].accepted_at_ps
                 << ",\"port_tx_at_ps\":" << issued[idx].port_tx_at_ps
                 << ",\"payload_bytes\":" << issued[idx].payload_bytes << "}";
        }
        json << "],\"terminals\":[";
        const auto& terms = v1_port->terminals();
        for (std::size_t idx = 0; idx < terms.size(); ++idx) {
            if (idx != 0) {
                json << ",";
            }
            json << "{\"token\":" << terms[idx].token
                 << ",\"wqe_id\":" << terms[idx].wqe_id
                 << ",\"kind\":\"delivered\""
                 << ",\"at_ps\":" << terms[idx].at_ps << "}";
        }
        json << "],\"live_tokens\":[";
        bool first_live = true;
        for (NetworkToken tok : v1_port->live()) {
            if (!first_live) {
                json << ",";
            }
            first_live = false;
            json << tok;
        }
        json << "]},";
    } else {
        for (std::size_t idx = 0; idx < records.size(); ++idx) {
            if (idx != 0) {
                json << ",";
            }
            const WqeRecord& rec = records[idx];
            json << "{\"token\":" << required(rec.network_token, "network_token")
                 << ",\"wqe_id\":" << rec.wqe_id
                 << ",\"accepted_at_ps\":"
                 << required(
                        rec.timeline.network_accepted_at_ps,
                        "network_accepted_at_ps")
                 << ",\"port_tx_at_ps\":"
                 << required(
                        rec.timeline.first_packet_at_ps, "first_packet_at_ps")
                 << ",\"payload_bytes\":" << rec.request.payload_bytes << "}";
        }
        json << "],\"terminals\":[";
        for (std::size_t idx = 0; idx < records.size(); ++idx) {
            if (idx != 0) {
                json << ",";
            }
            const WqeRecord& rec = records[idx];
            json << "{\"token\":" << required(rec.network_token, "network_token")
                 << ",\"wqe_id\":" << rec.wqe_id
                 << ",\"kind\":\"delivered\""
                 << ",\"at_ps\":"
                 << required(
                        rec.timeline.network_outcome_at_ps,
                        "network_outcome_at_ps")
                 << "}";
        }
        json << "],\"live_tokens\":[],\"packet_events\":[";
        const auto& evs = v2_port->events();
        for (std::size_t idx = 0; idx < evs.size(); ++idx) {
            if (idx != 0) {
                json << ",";
            }
            const RecordedPacketEvent& ev = evs[idx];
            const NetworkToken extent_token = required(
                nic.wqe(ev.wqe_id).network_token, "extent_token");
            json << "{\"attempt_token\":" << ev.attempt_token
                 << ",\"extent_token\":" << extent_token
                 << ",\"wqe_id\":" << ev.wqe_id
                 << ",\"event_kind\":\"" << packetEventKindName(ev.kind) << "\""
                 << ",\"event_time_ps\":" << ev.event_time_ps
                 << ",\"extent_index\":0"
                 << ",\"packet_index\":" << ev.packet_index
                 << ",\"transmission_attempt\":" << ev.transmission_attempt
                 << ",\"payload_offset_bytes\":" << ev.payload_offset_bytes
                 << ",\"payload_bytes\":" << ev.payload_bytes
                 << ",\"wire_bytes\":" << ev.wire_bytes
                 << ",\"packet_kind\":\"" << packetKindName(ev.packet_kind)
                 << "\"}";
        }
        json << "]},";
    }

    // WQEs array.
    json << "\"wqes\":[";
    for (std::size_t ordinal = 0; ordinal < records.size(); ++ordinal) {
        if (ordinal != 0) {
            json << ",";
        }
        const WqeRecord& rec = records[ordinal];
        Picoseconds port_tx_ps = 0;
        if (abi_version == kNetworkPortAbiVersionV1) {
            for (const IssuedExtent& item : v1_port->issued()) {
                if (item.wqe_id == rec.wqe_id) {
                    port_tx_ps = item.port_tx_at_ps;
                }
            }
        } else {
            port_tx_ps = required(
                rec.timeline.first_packet_at_ps, "first_packet_at_ps");
        }
        json << "{\"ordinal\":" << ordinal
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
             << "\""
             << ",\"cqe_visible_at_ps\":"
             << required(rec.timeline.cqe_visible_at_ps, "cqe_visible_at_ps")
             << ",\"polled_at_ps\":"
             << required(rec.timeline.polled_at_ps, "polled_at_ps");
        if (abi_version == kNetworkPortAbiVersionV2) {
            std::optional<Picoseconds> first_rx;
            std::optional<Picoseconds> last_rx;
            for (const RecordedPacketEvent& ev : v2_port->events()) {
                if (ev.wqe_id == rec.wqe_id
                    && ev.kind == NetworkEventKind::PacketRxArrived) {
                    if (!first_rx.has_value()
                        || ev.event_time_ps < *first_rx) {
                        first_rx = ev.event_time_ps;
                    }
                    if (!last_rx.has_value() || ev.event_time_ps > *last_rx) {
                        last_rx = ev.event_time_ps;
                    }
                }
            }
            json << ",\"first_packet_at_ps\":"
                 << required(
                        rec.timeline.first_packet_at_ps, "first_packet_at_ps")
                 << ",\"last_packet_at_ps\":"
                 << required(
                        rec.timeline.last_packet_at_ps, "last_packet_at_ps")
                 << ",\"first_rx_at_ps\":" << required(first_rx, "first_rx")
                 << ",\"last_rx_at_ps\":" << required(last_rx, "last_rx");
        }
        json << "}";
    }
    json << "],\"cqe_order\":[";
    for (std::size_t idx = 0; idx < output.completions.size(); ++idx) {
        if (idx != 0) {
            json << ",";
        }
        json << output.completions[idx].wqe_id;
    }
    json << "],\"jct_ps\":" << output.jct_ps << "}";
    return json.str();
}

void writeObservationsFile(std::uint32_t abi_version, const std::string& path) {
    std::ostringstream doc;
    doc << "{"
        << "\"schema\":\"simllm-rnic-dma-observations-v1\","
        << "\"factory\":\"htsim\","
        << "\"network_abi_version\":" << abi_version << ","
        << "\"single_wqe\":[";
    bool first = true;
    if (abi_version == kNetworkPortAbiVersionV1) {
        for (const Arm arm : {Arm::HostBounce, Arm::GpuDirect}) {
            for (const std::uint64_t payload :
                 {UINT64_C(4096), UINT64_C(16384)}) {
                for (const std::uint16_t lanes :
                     {std::uint16_t{8}, std::uint16_t{16}}) {
                    for (const std::uint64_t rate :
                         {UINT64_C(200), UINT64_C(400)}) {
                        if (!first) {
                            doc << ",";
                        }
                        first = false;
                        doc << renderCellJson(
                            arm, payload, lanes, rate, 1, abi_version);
                    }
                }
            }
        }
    } else {
        for (const Arm arm : {Arm::HostBounce, Arm::GpuDirect}) {
            for (const std::uint64_t rate : {UINT64_C(200), UINT64_C(400)}) {
                if (!first) {
                    doc << ",";
                }
                first = false;
                doc << renderCellJson(
                    arm, UINT64_C(16384), 16, rate, 1, abi_version);
            }
        }
    }
    doc << "],\"fifo\":[";
    first = true;
    for (const std::uint64_t rate : {UINT64_C(200), UINT64_C(400)}) {
        if (!first) {
            doc << ",";
        }
        first = false;
        doc << renderCellJson(
            Arm::GpuDirect, UINT64_C(4096), 16, rate, 2, abi_version);
    }
    doc << "]}\n";

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open output path: " + path);
    }
    out << doc.str();
    out.flush();
    if (!out) {
        throw std::runtime_error("failed writing observations to: " + path);
    }
}

void runOrderingDomainOracleJson() {
    auto fabric = std::make_shared<PcieFabric>(fabricConfig(8, kHostEndpoint));
    auto registry = std::make_shared<VirtualHostMemory>(
        VirtualHostMemoryConfig{});

    Picoseconds retired_horizon_ps = 0;
    {
        GpuDeviceAttachments gpu_attachments;
        gpu_attachments.shared_pcie_fabric = fabric;
        gpu_attachments.shared_memory = registry;
        GpuDevice gpu(gpuConfig(8, Arm::HostBounce), gpu_attachments);
        GpuFabricTransfer ordered = stagingTransfer(16384);
        ordered.ordering = PcieOrdering::VisibilityDependency;
        const GpuFabricTransferRecord rec = gpu.transfer(ordered);
        retired_horizon_ps = rec.completed_at_ps;
        gpu.validateInvariants();
    }

    const std::uint64_t gen_before = fabric->generation();
    const PcieClassAccounting total_before = fabric->totalAccounting();

    bool gpu_reclaim_rejected = false;
    try {
        GpuDeviceAttachments attachments;
        attachments.shared_pcie_fabric = fabric;
        attachments.shared_memory = registry;
        GpuDeviceConfig reclaimed = gpuConfig(8, Arm::HostBounce);
        reclaimed.fabric.endpoint_id = kGpuEndpoint + 10;
        reclaimed.fabric.ordering_domain = kGpuOrderingDomain;
        reclaimed.memory.device_owner_id = kGpuOwner + 10;
        reclaimed.memory.allocations.front().allocation_id =
            kPeerAllocation + 10;
        reclaimed.memory.allocations.front().device_owner_id = kGpuOwner + 10;
        GpuDevice second(reclaimed, attachments);
        (void)second;
    } catch (const std::invalid_argument&) {
        gpu_reclaim_rejected = true;
    }

    bool rnic_cross_reclaim_rejected = false;
    try {
        ObservedV1Port dummy_port(4096, 200);
        RnicDeviceAttachments attachments;
        attachments.shared_pcie_fabric = fabric;
        attachments.shared_host_memory = registry;
        attachments.network_port = &dummy_port;
        RnicDeviceConfig reclaimed = nicConfig(
            8, kHostEndpoint, kNicEndpoint, kNetworkPortAbiVersionV1, 200);
        reclaimed.dma.shared_ordering_domain_namespace = 0;
        reclaimed.dma.work_queue.pcie_submission_ordering_domain =
            kGpuOrderingDomain;
        reclaimed.dma.work_queue.pcie_completion_ordering_domain =
            kGpuOrderingDomain + 1;
        RnicDevice nic(reclaimed, attachments);
        (void)nic;
    } catch (const std::invalid_argument&) {
        rnic_cross_reclaim_rejected = true;
    }

    // Release an RNIC's namespace-derived ordering domains (21, 20) and verify
    // reclaiming that namespace on the same fabric is also refused.
    {
        ObservedV1Port port_one(4096, 200);
        RnicDeviceAttachments attachments;
        attachments.shared_pcie_fabric = fabric;
        attachments.shared_host_memory = registry;
        attachments.network_port = &port_one;
        RnicDevice nic_one(
            nicConfig(
                8, kHostEndpoint, kNicEndpoint, kNetworkPortAbiVersionV1, 200),
            attachments);
        nic_one.validateInvariants();
    }
    const std::uint64_t gen_after_nic_one = fabric->generation();
    bool rnic_namespace_reclaim_rejected = false;
    try {
        ObservedV1Port port_two(4096, 200);
        RnicDeviceAttachments attachments;
        attachments.shared_pcie_fabric = fabric;
        attachments.shared_host_memory = registry;
        attachments.network_port = &port_two;
        RnicDeviceConfig cfg_two = nicConfig(
            8, kHostEndpoint, kNicEndpoint + 20, kNetworkPortAbiVersionV1, 200);
        cfg_two.host_memory.device_owner_id = kNicOwner + 20;
        for (HostMemoryAllocation& alloc : cfg_two.host_memory.allocations) {
            alloc.allocation_id += 200;
            alloc.device_owner_id = kNicOwner + 20;
        }
        cfg_two.host_memory.work_queue.qpc_icm_allocation_id += 200;
        cfg_two.host_memory.work_queue.sq_ring_allocation_id += 200;
        cfg_two.host_memory.work_queue.rq_ring_allocation_id += 200;
        cfg_two.host_memory.work_queue.cq_ring_allocation_id += 200;
        cfg_two.host_memory.work_queue.doorbell_record_allocation_id += 200;
        RnicDevice nic_two(cfg_two, attachments);
        (void)nic_two;
    } catch (const std::invalid_argument&) {
        rnic_namespace_reclaim_rejected = true;
    }

    const bool generation_unchanged =
        (fabric->generation() == gen_before)
        && (gen_after_nic_one == gen_before)
        && (fabric->totalAccounting().transactions
            == total_before.transactions);

    // Direct fabric submit on retired domain 31 at t = 10,000 ps must not
    // inherit the retired 568,750 ps visibility horizon.
    PcieTransactionRequest probe;
    probe.client_id = kGpuRequester;
    probe.client_token = 500;
    probe.service_class = PcieServiceClass::DoorbellRecord;
    probe.operation = PcieOperation::HostStore;
    probe.ordering = PcieOrdering::VisibilityDependency;
    probe.path_id = kHostPathId;
    probe.ordering_domain = kGpuOrderingDomain;
    probe.useful_bytes = 4;
    probe.transfer_bytes = 4;
    probe.submitted_at_ps = 10000;
    const auto probed = fabric->submit(probe);
    fabric->validateInvariants();

    // Verify failed-constructor rollback remains retryable on a fresh fabric.
    auto ctor_fabric =
        std::make_shared<PcieFabric>(simllm::rnic::defaultPcieFabricConfig());
    bool aborted_ctor_failed = false;
    {
        RnicDeviceAttachments att;
        att.shared_pcie_fabric = ctor_fabric;
        RnicDeviceConfig bad;
        bad.identity.qpn = 44;
        bad.identity.policy_context_token = 1044;
        bad.work_queue.sq_id = 1;
        bad.work_queue.cq_id = 1;
        bad.work_queue.source = 1;
        bad.work_queue.qpn = 44;
        bad.work_queue.policy_context_token = 1044;
        bad.qpc.enabled = false;
        bad.dma.enabled = true;
        bad.dma.shared_ordering_domain_namespace = 44;
        bad.dma.work_queue.pcie_uar_path_id = 2;
        try {
            RnicDevice invalid(bad, att);
            (void)invalid;
        } catch (const std::invalid_argument&) {
            aborted_ctor_failed = true;
        }
    }
    bool aborted_ctor_retry_allowed = false;
    if (aborted_ctor_failed) {
        RnicDeviceAttachments att;
        att.shared_pcie_fabric = ctor_fabric;
        RnicDeviceConfig good;
        good.identity.qpn = 44;
        good.identity.policy_context_token = 1044;
        good.work_queue.sq_id = 1;
        good.work_queue.cq_id = 1;
        good.work_queue.source = 1;
        good.work_queue.qpn = 44;
        good.work_queue.policy_context_token = 1044;
        good.qpc.enabled = false;
        good.dma.enabled = true;
        good.dma.shared_ordering_domain_namespace = 44;
        RnicDevice valid(good, att);
        aborted_ctor_retry_allowed =
            valid.pcieBinding().has_value()
            && valid.pcieBinding()->pcie_submission_ordering_domain == 89
            && valid.pcieBinding()->pcie_completion_ordering_domain == 88;
        valid.validateInvariants();
    }

    std::cout
        << "{"
        << "\"retired_horizon_ps\":" << retired_horizon_ps << ","
        << "\"released_gpu_domain_reclaim_rejected\":"
        << (gpu_reclaim_rejected ? "true" : "false") << ","
        << "\"released_rnic_domain_reclaim_rejected\":"
        << ((rnic_cross_reclaim_rejected && rnic_namespace_reclaim_rejected)
                ? "true"
                : "false")
        << ","
        << "\"generation_unchanged_on_rejection\":"
        << (generation_unchanged ? "true" : "false") << ","
        << "\"direct_submit_inherited_ordering_wait_ps\":"
        << probed.waits.ordering_ps << ","
        << "\"direct_submit_completed_at_ps\":" << probed.completed_at_ps << ","
        << "\"aborted_ctor_retry_allowed\":"
        << (aborted_ctor_retry_allowed ? "true" : "false")
        << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode;
        std::string out_path;
        std::uint32_t abi_version = kNetworkPortAbiVersionV1;
        for (int idx = 1; idx < argc; ++idx) {
            const std::string arg = argv[idx];
            if (arg == "--mode" && idx + 1 < argc) {
                mode = argv[++idx];
            } else if (arg == "--out" && idx + 1 < argc) {
                out_path = argv[++idx];
            } else if (arg == "--abi" && idx + 1 < argc) {
                const std::string val = argv[++idx];
                if (val == "1") {
                    abi_version = kNetworkPortAbiVersionV1;
                } else if (val == "2") {
                    abi_version = kNetworkPortAbiVersionV2;
                } else {
                    std::cerr << "unsupported --abi: " << val << '\n';
                    return 2;
                }
            } else {
                std::cerr << "unknown argument: " << arg << '\n';
                return 2;
            }
        }
        if (mode == "e1-json") {
            runOrderingDomainOracleJson();
            return 0;
        }
        if (mode == "emit-observations") {
            if (out_path.empty()) {
                std::cerr << "--out is required for --mode emit-observations\n";
                return 2;
            }
            writeObservationsFile(abi_version, out_path);
            return 0;
        }
        std::cerr << "usage: simllm_rnic_dma_gpu_projection_probe "
                  << "--mode <e1-json|emit-observations> "
                  << "[--abi <1|2>] [--out <path>]\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "probe failed: " << error.what() << '\n';
        return 1;
    }
}
