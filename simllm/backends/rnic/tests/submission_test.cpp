#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "simllm/rnic/rnic_device.h"
#include "simllm/rnic/session_record.h"

namespace {

using simllm::rnic::CompletionEntry;
using simllm::rnic::HostMemoryAccessRecord;
using simllm::rnic::HostMemoryAllocation;
using simllm::rnic::HostMemoryObjectKind;
using simllm::rnic::HostMemoryOwnerKind;
using simllm::rnic::HostMemoryTranslationStage;
using simllm::rnic::PcieEndpointKind;
using simllm::rnic::PciePathConfig;
using simllm::rnic::PcieServiceClass;
using simllm::rnic::Picoseconds;
using simllm::rnic::PostStatus;
using simllm::rnic::RnicCqConsumerTaskLink;
using simllm::rnic::RnicCqConsumptionRecord;
using simllm::rnic::RnicDevice;
using simllm::rnic::RnicDeviceConfig;
using simllm::rnic::RnicProducerShape;
using simllm::rnic::RnicProducerTaskLink;
using simllm::rnic::RnicSubmissionAgent;
using simllm::rnic::RnicSubmissionAgentKind;
using simllm::rnic::RnicSubmissionProfile;
using simllm::rnic::RnicSubmissionRecord;
using simllm::rnic::RnicUarMappingOwner;
using simllm::rnic::WorkRequest;
using simllm::rnic::WorkRequestDataMemory;
using simllm::rnic::makeStructuralSessionConfigRecord;
using simllm::rnic::rnicSha256Hex;
using simllm::rnic::toString;
using simllm::rnic::validateRnicSessionConfigRecord;

constexpr std::uint64_t kDeviceOwner = 920;
constexpr std::uint32_t kQpn = 19;
constexpr std::uint64_t kSqId = 201;
constexpr std::uint64_t kRqId = 202;
constexpr std::uint64_t kCqId = 203;
constexpr std::uint32_t kMkey = 177;
constexpr std::uint64_t kQpcAllocation = 21;
constexpr std::uint64_t kSqAllocation = 22;
constexpr std::uint64_t kRqAllocation = 23;
constexpr std::uint64_t kCqAllocation = 24;
constexpr std::uint64_t kDoorbellAllocation = 25;
constexpr std::uint64_t kDataAllocation = 26;
constexpr std::uint64_t kDescriptorAllocation = 27;
constexpr std::uint32_t kRnicRequester = 9100;

class TestRunner {
public:
    void check(bool condition, const std::string& message) {
        if (!condition) {
            ++failures_;
            std::cerr << "FAIL: " << message << '\n';
        }
    }

    template <typename Expected, typename Callable>
    void expectThrowAs(Callable&& callable, const std::string& message) {
        try {
            callable();
            check(false, message);
        } catch (const Expected&) {
            check(true, message);
        } catch (const std::exception& error) {
            check(false, message + "; wrong exception: " + error.what());
        } catch (...) {
            check(false, message + "; wrong non-standard exception");
        }
    }

    template <typename Expected, typename Callable>
    void expectThrowAsWithMessage(
        Callable&& callable,
        const std::string& expected_message,
        const std::string& message) {
        try {
            callable();
            check(false, message);
        } catch (const Expected& error) {
            check(
                error.what() == expected_message,
                message + "; unexpected exception message: " + error.what());
        } catch (const std::exception& error) {
            check(false, message + "; wrong exception: " + error.what());
        } catch (...) {
            check(false, message + "; wrong non-standard exception");
        }
    }

    int failures() const noexcept { return failures_; }

private:
    int failures_{0};
};

const char* endpointName(PcieEndpointKind endpoint) {
    switch (endpoint) {
    case PcieEndpointKind::HostPinnedMemory:
        return "host_pinned_memory";
    case PcieEndpointKind::GpuMemory:
        return "gpu_memory";
    case PcieEndpointKind::MmioBar:
        return "mmio_bar";
    case PcieEndpointKind::DeviceMemory:
        return "device_memory";
    default:
        return "invalid";
    }
}

bool sameAgent(
    const RnicSubmissionAgent& lhs,
    const RnicSubmissionAgent& rhs) {
    return lhs.version == rhs.version && lhs.kind == rhs.kind
        && lhs.id == rhs.id;
}

HostMemoryAllocation makeAllocation(
    std::uint64_t allocation_id,
    HostMemoryObjectKind object_kind,
    HostMemoryOwnerKind owner_kind,
    std::uint64_t owner_id,
    PcieEndpointKind endpoint,
    std::uint32_t path_id,
    std::uint64_t slot,
    std::size_t page_count,
    std::uint64_t length_bytes,
    std::optional<std::uint32_t> mkey = std::nullopt) {
    constexpr std::uint64_t page_size = 4096;
    HostMemoryAllocation allocation;
    allocation.allocation_id = allocation_id;
    allocation.device_owner_id = kDeviceOwner;
    allocation.object_kind = object_kind;
    allocation.owner_kind = owner_kind;
    allocation.owner_id = owner_id;
    allocation.endpoint = endpoint;
    allocation.path_id = path_id;
    allocation.virtual_address =
        UINT64_C(0x300000000) + slot * 4 * page_size;
    allocation.length_bytes = length_bytes;
    allocation.pages.page_size_bytes = page_size;
    for (std::size_t page = 0; page < page_count; ++page) {
        allocation.pages.physical_page_addresses.push_back(
            UINT64_C(0x400000000) + (slot * 4 + page) * page_size);
    }
    allocation.mkey = mkey;
    return allocation;
}

std::uint32_t producerId(RnicProducerShape shape) {
    switch (shape) {
    case RnicProducerShape::HostCpuDriver:
        return 7101;
    case RnicProducerShape::CpuProxy:
        return 7102;
    case RnicProducerShape::GpuInitiated:
        return 7103;
    default:
        throw std::logic_error("invalid fixture producer shape");
    }
}

std::uint32_t consumerId(RnicProducerShape shape) {
    switch (shape) {
    case RnicProducerShape::HostCpuDriver:
        return 8101;
    case RnicProducerShape::CpuProxy:
        return 8102;
    case RnicProducerShape::GpuInitiated:
        return 8103;
    default:
        throw std::logic_error("invalid fixture producer shape");
    }
}

RnicDeviceConfig submissionConfig(RnicProducerShape shape) {
    const bool gpu_initiated = shape == RnicProducerShape::GpuInitiated;
    const bool cpu_proxy = shape == RnicProducerShape::CpuProxy;
    const PcieEndpointKind ring_endpoint = gpu_initiated
        ? PcieEndpointKind::GpuMemory
        : PcieEndpointKind::HostPinnedMemory;
    const std::uint32_t ring_path = gpu_initiated ? 3 : 2;
    const PcieEndpointKind data_endpoint =
        shape == RnicProducerShape::HostCpuDriver
        ? PcieEndpointKind::HostPinnedMemory
        : PcieEndpointKind::GpuMemory;
    const std::uint32_t data_path =
        data_endpoint == PcieEndpointKind::GpuMemory ? 3 : 2;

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
    PciePathConfig gpu_path;
    gpu_path.path_id = 3;
    gpu_path.endpoint = PcieEndpointKind::GpuMemory;
    config.dma.fabric.paths.push_back(gpu_path);
    config.dma.work_queue.pcie_doorbell_record_path_id = ring_path;
    config.dma.work_queue.pcie_sq_memory_path_id = ring_path;
    config.dma.work_queue.pcie_cq_memory_path_id = ring_path;
    config.host_memory.enabled = true;
    config.host_memory.device_owner_id = kDeviceOwner;
    config.host_memory.work_queue.qpc_icm_allocation_id = kQpcAllocation;
    config.host_memory.work_queue.sq_ring_allocation_id = kSqAllocation;
    config.host_memory.work_queue.rq_ring_allocation_id = kRqAllocation;
    config.host_memory.work_queue.cq_ring_allocation_id = kCqAllocation;
    config.host_memory.work_queue.doorbell_record_allocation_id =
        kDoorbellAllocation;
    config.host_memory.allocations = {
        makeAllocation(
            kQpcAllocation,
            HostMemoryObjectKind::QpcIcm,
            HostMemoryOwnerKind::QueuePair,
            kQpn,
            PcieEndpointKind::HostPinnedMemory,
            2,
            1,
            1,
            256),
        makeAllocation(
            kSqAllocation,
            HostMemoryObjectKind::SqRing,
            HostMemoryOwnerKind::SendQueue,
            kSqId,
            ring_endpoint,
            ring_path,
            2,
            1,
            16 * 64),
        makeAllocation(
            kRqAllocation,
            HostMemoryObjectKind::RqRing,
            HostMemoryOwnerKind::ReceiveQueue,
            kRqId,
            PcieEndpointKind::HostPinnedMemory,
            2,
            3,
            1,
            16 * 64),
        makeAllocation(
            kCqAllocation,
            HostMemoryObjectKind::CqRing,
            HostMemoryOwnerKind::CompletionQueue,
            kCqId,
            ring_endpoint,
            ring_path,
            4,
            1,
            16 * 64),
        makeAllocation(
            kDoorbellAllocation,
            HostMemoryObjectKind::DoorbellRecord,
            HostMemoryOwnerKind::SendQueue,
            kSqId,
            ring_endpoint,
            ring_path,
            5,
            1,
            4),
        makeAllocation(
            kDataAllocation,
            HostMemoryObjectKind::DataRegion,
            HostMemoryOwnerKind::MemoryRegion,
            kMkey,
            data_endpoint,
            data_path,
            6,
            2,
            8192,
            kMkey),
    };
    config.submission.producer_shape = shape;
    config.submission.producer_id = producerId(shape);
    config.submission.cq_consumer_id = consumerId(shape);
    config.submission.rnic_requester_id = kRnicRequester;
    if (cpu_proxy) {
        config.submission.descriptor_writer_id = 7202;
        config.submission.descriptor_queue_allocation_id =
            kDescriptorAllocation;
        config.host_memory.allocations.push_back(makeAllocation(
            kDescriptorAllocation,
            HostMemoryObjectKind::DescriptorQueue,
            HostMemoryOwnerKind::SubmissionProducer,
            7202,
            PcieEndpointKind::HostPinnedMemory,
            2,
            7,
            1,
            4096));
    }
    return config;
}

std::size_t countObject(
    const std::vector<HostMemoryAccessRecord>& accesses,
    HostMemoryObjectKind kind) {
    return static_cast<std::size_t>(std::count_if(
        accesses.begin(), accesses.end(), [kind](const auto& access) {
            return access.object_kind == kind;
        }));
}

std::size_t countStage(
    const std::vector<HostMemoryAccessRecord>& accesses,
    HostMemoryObjectKind kind,
    HostMemoryTranslationStage stage) {
    std::size_t count = 0;
    for (const HostMemoryAccessRecord& access : accesses) {
        if (access.object_kind == kind) {
            count += static_cast<std::size_t>(std::count(
                access.translation_stages.begin(),
                access.translation_stages.end(),
                stage));
        }
    }
    return count;
}

WorkRequest fixtureRequest(std::size_t index) {
    WorkRequest request;
    request.wr_id = index + 1;
    request.flow_id = 2000 + index;
    request.destination = 2;
    request.payload_bytes = 64;
    request.signaled = true;
    WorkRequestDataMemory data;
    data.allocation_id = kDataAllocation;
    data.mkey = kMkey;
    data.allocation_offset_bytes = 4096;
    request.data_memory = data;
    return request;
}

struct StudyRow {
    RnicProducerShape producer_shape{RnicProducerShape::HostCpuDriver};
    std::size_t batch_size{0};
    RnicSubmissionProfile profile;
    PcieEndpointKind data_endpoint{PcieEndpointKind::HostPinnedMemory};
    std::size_t submission_records{0};
    std::size_t cq_consumption_records{0};
    std::size_t completed_wqes{0};
    std::size_t qpc_fetches{0};
    std::uint64_t qpc_icm_transactions{0};
    std::size_t qpc_mkey_events{0};
    std::size_t qpc_mpt_events{0};
    std::size_t qpc_mtt_events{0};
    std::size_t data_mkey_events{0};
    std::size_t data_mpt_events{0};
    std::size_t data_mtt_events{0};
    bool qpc_stays_host_icm{false};
    bool exactly_one_cq_consumer{false};
    bool identities_separate_from_qpn{false};
    bool invariants_valid{false};
};

StudyRow runFixture(
    RnicProducerShape shape,
    std::size_t batch_size,
    const std::optional<RnicProducerTaskLink>& producer_task = std::nullopt,
    Picoseconds ring_at_ps = 0,
    RnicSubmissionRecord* projected_submission = nullptr) {
    RnicDevice device(submissionConfig(shape));
    if (!device.submissionProfile().has_value()) {
        throw std::logic_error("submission fixture lacks a profile");
    }
    for (std::size_t index = 0; index < batch_size; ++index) {
        const WorkRequest request = fixtureRequest(index);
        if (device.postSend(request, 0).status != PostStatus::Accepted) {
            throw std::logic_error("submission fixture post failed");
        }
    }
    const auto doorbell = producer_task.has_value()
        ? device.ringDoorbell(ring_at_ps, *producer_task)
        : device.ringDoorbell(ring_at_ps);
    if (doorbell.wqe_count != batch_size) {
        throw std::logic_error("submission fixture doorbell failed");
    }

    std::vector<CompletionEntry> completions;
    Picoseconds now_ps = ring_at_ps;
    std::size_t iterations = 0;
    while (device.hasPendingPhysicalWork()) {
        const std::optional<Picoseconds> next = device.nextEventTime();
        if (!next.has_value() || *next < now_ps || ++iterations > 1000) {
            throw std::logic_error("submission fixture lost event progress");
        }
        now_ps = *next;
        static_cast<void>(device.progress(now_ps));
        std::vector<CompletionEntry> polled = device.pollCompletionQueue(
            std::numeric_limits<std::size_t>::max(), now_ps);
        completions.insert(
            completions.end(), polled.begin(), polled.end());
    }
    device.validateInvariants();

    const RnicSubmissionProfile& profile = *device.submissionProfile();
    const auto& accesses = device.memoryAccesses();
    const auto& submissions = device.submissionRecords();
    const auto& consumptions = device.cqConsumptionRecords();
    const HostMemoryAllocation& qpc =
        device.hostMemory()->allocation(kQpcAllocation);
    const HostMemoryAllocation& data =
        device.hostMemory()->allocation(kDataAllocation);
    const bool sole_consumer = consumptions.size() == batch_size
        && std::all_of(
            consumptions.begin(),
            consumptions.end(),
            [&profile](const RnicCqConsumptionRecord& record) {
                return sameAgent(record.consumer, profile.cq_consumer);
            });
    // Doorbell producer identity depends on the selected shape, so check it
    // separately from all device-initiated accesses.
    const bool clients_match = std::all_of(
        accesses.begin(), accesses.end(), [shape](const auto& access) {
            return access.client_id
                == (access.object_kind == HostMemoryObjectKind::DoorbellRecord
                        ? producerId(shape)
                        : kRnicRequester);
        });
    if (projected_submission != nullptr) {
        if (submissions.empty()) {
            throw std::logic_error("linked fixture produced no submission record");
        }
        *projected_submission = submissions.front();
    }

    StudyRow row;
    row.producer_shape = shape;
    row.batch_size = batch_size;
    row.profile = profile;
    row.data_endpoint = data.endpoint;
    row.submission_records = submissions.size();
    row.cq_consumption_records = consumptions.size();
    row.completed_wqes = completions.size();
    row.qpc_fetches = countObject(accesses, HostMemoryObjectKind::QpcIcm);
    row.qpc_icm_transactions =
        device.pcieFabric()->accounting(PcieServiceClass::QpcIcm).transactions;
    row.qpc_mkey_events = countStage(
        accesses,
        HostMemoryObjectKind::QpcIcm,
        HostMemoryTranslationStage::Mkey);
    row.qpc_mpt_events = countStage(
        accesses,
        HostMemoryObjectKind::QpcIcm,
        HostMemoryTranslationStage::Mpt);
    row.qpc_mtt_events = countStage(
        accesses,
        HostMemoryObjectKind::QpcIcm,
        HostMemoryTranslationStage::Mtt);
    row.data_mkey_events = countStage(
        accesses,
        HostMemoryObjectKind::DataRegion,
        HostMemoryTranslationStage::Mkey);
    row.data_mpt_events = countStage(
        accesses,
        HostMemoryObjectKind::DataRegion,
        HostMemoryTranslationStage::Mpt);
    row.data_mtt_events = countStage(
        accesses,
        HostMemoryObjectKind::DataRegion,
        HostMemoryTranslationStage::Mtt);
    row.qpc_stays_host_icm =
        qpc.endpoint == PcieEndpointKind::HostPinnedMemory
        && row.qpc_fetches == batch_size && row.qpc_mkey_events == 0
        && row.qpc_mpt_events == 0 && row.qpc_mtt_events == 0;
    row.exactly_one_cq_consumer = sole_consumer;
    row.identities_separate_from_qpn = profile.producer.id != kQpn
        && profile.cq_consumer.id != kQpn
        && profile.rnic_requester_id != kQpn
        && (!profile.descriptor_writer.has_value()
            || profile.descriptor_writer->id != kQpn)
        && clients_match;
    row.invariants_valid = true;
    return row;
}

void checkStudyRow(TestRunner& test, const StudyRow& row) {
    const std::size_t batch = row.batch_size;
    test.check(row.submission_records == batch, "submission record count");
    test.check(
        row.cq_consumption_records == batch,
        "CQ-consumption record count");
    test.check(row.completed_wqes == batch, "completed WQE count");
    test.check(row.qpc_fetches == batch, "QPC fetch count");
    test.check(row.qpc_icm_transactions == batch, "QpcIcm count");
    test.check(row.qpc_mkey_events == 0, "QPC has no MKey event");
    test.check(row.qpc_mpt_events == 0, "QPC has no MPT event");
    test.check(row.qpc_mtt_events == 0, "QPC has no MTT event");
    test.check(row.data_mkey_events == batch, "data MKey count");
    test.check(row.data_mpt_events == batch, "data MPT count");
    test.check(row.data_mtt_events == batch, "data MTT count");
    test.check(row.qpc_stays_host_icm, "QPC remains host ICM");
    test.check(row.exactly_one_cq_consumer, "CQ has one consumer");
    test.check(
        row.identities_separate_from_qpn,
        "agent identities are separate from QPN");
    test.check(row.invariants_valid, "fixture invariants valid");
}

void testValidationAndAtomicity(TestRunner& test) {
    RnicDeviceConfig gpu_mismatch = submissionConfig(
        RnicProducerShape::GpuInitiated);
    gpu_mismatch.host_memory.allocations[1].endpoint =
        PcieEndpointKind::HostPinnedMemory;
    gpu_mismatch.host_memory.allocations[1].path_id = 2;
    test.expectThrowAs<std::invalid_argument>(
        [&]() { RnicDevice device(gpu_mismatch); },
        "GPU producer rejects a host SQ");

    RnicDeviceConfig inactive_rq = submissionConfig(
        RnicProducerShape::HostCpuDriver);
    inactive_rq.host_memory.allocations[2].endpoint =
        PcieEndpointKind::GpuMemory;
    inactive_rq.host_memory.allocations[2].path_id = 3;
    try {
        RnicDevice device(inactive_rq);
        device.validateInvariants();
        test.check(
            true,
            "send-only RQ placement remains an explicit inactive latitude");
    } catch (const std::exception& error) {
        test.check(
            false,
            std::string("send-only RQ placement latitude; ") + error.what());
    }

    RnicDeviceConfig qpc_gpu = submissionConfig(
        RnicProducerShape::GpuInitiated);
    qpc_gpu.host_memory.allocations[0].endpoint = PcieEndpointKind::GpuMemory;
    qpc_gpu.host_memory.allocations[0].path_id = 3;
    test.expectThrowAs<std::invalid_argument>(
        [&]() { RnicDevice device(qpc_gpu); },
        "every producer rejects GPU-resident QPC ICM");

    RnicDeviceConfig proxy_missing = submissionConfig(
        RnicProducerShape::CpuProxy);
    proxy_missing.submission.descriptor_queue_allocation_id = 0;
    test.expectThrowAs<std::invalid_argument>(
        [&]() { RnicDevice device(proxy_missing); },
        "CPU proxy requires its descriptor queue");

    RnicDeviceConfig scalar;
    scalar.submission.producer_shape = RnicProducerShape::GpuInitiated;
    scalar.submission.producer_id = 1;
    scalar.submission.cq_consumer_id = 2;
    scalar.submission.rnic_requester_id = 3;
    test.expectThrowAs<std::invalid_argument>(
        [&]() { RnicDevice device(scalar); },
        "DMA-off device rejects active submission fields");

    RnicDevice device(submissionConfig(RnicProducerShape::GpuInitiated));
    const std::uint64_t generation = device.pcieFabric()->generation();
    WorkRequest invalid;
    invalid.wr_id = 1;
    invalid.flow_id = 1;
    invalid.destination = 2;
    invalid.payload_bytes = 64;
    invalid.data_memory = WorkRequestDataMemory{};
    invalid.data_memory->allocation_id = kDataAllocation;
    invalid.data_memory->mkey = kMkey + 1;
    invalid.data_memory->allocation_offset_bytes = 4096;
    test.expectThrowAs<std::invalid_argument>(
        [&]() { static_cast<void>(device.postSend(invalid, 0)); },
        "bad GPU data descriptor rejects");
    test.check(
        device.records().empty() && device.submissionRecords().empty()
            && device.cqConsumptionRecords().empty()
            && device.pcieFabric()->generation() == generation,
        "failed GPU post preserves all ledgers and fabric state");
    test.check(
        device.pollCompletionQueue(1, 0).empty()
            && device.cqConsumptionRecords().empty(),
        "empty CQ poll creates no consumption record");
}

void testDefaultAndSessionSchema(TestRunner& test) {
    RnicDevice scalar{RnicDeviceConfig{}};
    test.check(
        !scalar.submissionProfile().has_value()
            && scalar.submissionRecords().empty()
            && scalar.cqConsumptionRecords().empty(),
        "DMA-off default retains no submission state");

    RnicDeviceConfig dma;
    dma.dma.enabled = true;
    RnicDevice default_dma(dma);
    test.check(
        default_dma.submissionProfile().has_value()
            && default_dma.submissionProfile()->producer_shape
                == RnicProducerShape::HostCpuDriver
            && default_dma.submissionProfile()->producer.id == dma.identity.qpn
            && default_dma.submissionProfile()->rnic_requester_id
                == dma.identity.qpn,
        "DMA default resolves to the byte-compatible host CPU identity");

    RnicDevice host(submissionConfig(RnicProducerShape::HostCpuDriver));
    auto v2_record = makeStructuralSessionConfigRecord(
        "submission-v2", "rnic-nn", host);
    const std::string v3_schema = "simllm-rnic-effective-hardware-v3";
    const std::string v2_schema = "simllm-rnic-effective-hardware-v2";
    std::size_t schema_position =
        v2_record.effective_hardware_json->find(v3_schema);
    const std::string submission_field = ",\"submission\":{";
    std::size_t submission_position =
        v2_record.effective_hardware_json->find(submission_field);
    std::size_t submission_end = submission_position == std::string::npos
        ? std::string::npos
        : v2_record.effective_hardware_json->find(
              '}', submission_position + submission_field.size());
    if (schema_position == std::string::npos
        || submission_position == std::string::npos
        || submission_end == std::string::npos) {
        test.check(false, "v2 compatibility fixture found v3 fields");
    } else {
        v2_record.effective_hardware_json->replace(
            schema_position, v3_schema.size(), v2_schema);
        v2_record.effective_hardware_json->erase(
            submission_position, submission_end - submission_position + 1U);
        v2_record.hardware_config_sha256 = rnicSha256Hex(
            *v2_record.effective_hardware_json);
        try {
            validateRnicSessionConfigRecord(v2_record);
            test.check(true, "native parser retains strict v2 compatibility");
        } catch (const std::exception& error) {
            test.check(
                false,
                std::string("native parser retains strict v2 compatibility; ")
                    + error.what());
        }
    }

    RnicDevice proxy(submissionConfig(RnicProducerShape::CpuProxy));
    auto record = makeStructuralSessionConfigRecord(
        "submission", "rnic-nn", proxy);
    test.check(
        record.effective_hardware_json.has_value()
            && record.effective_hardware_json->find(
                   "simllm-rnic-effective-hardware-v3")
                != std::string::npos
            && record.effective_hardware_json->find(
                   "\"producer_shape\":\"cpu_proxy\"")
                != std::string::npos
            && record.effective_hardware_json->find(
                   "\"descriptor_queue_allocation_id\":27")
                != std::string::npos,
        "effective hardware v3 records the resolved proxy shape");

    const std::string needle =
        "\"queue_endpoint\":\"host_pinned_memory\"";
    const std::string replacement =
        "\"queue_endpoint\":\"gpu_memory\"";
    const std::size_t position = record.effective_hardware_json->find(needle);
    if (position == std::string::npos) {
        test.check(false, "strict-schema mutation fixture found its field");
        return;
    }
    record.effective_hardware_json->replace(
        position, needle.size(), replacement);
    record.hardware_config_sha256 = rnicSha256Hex(
        *record.effective_hardware_json);
    test.expectThrowAs<std::invalid_argument>(
        [&]() { validateRnicSessionConfigRecord(record); },
        "strict v3 parser rejects shape and endpoint disagreement");
}

RnicProducerTaskLink producerTaskLink(
    RnicProducerShape shape,
    const std::string& task_id,
    std::uint32_t owner_id,
    Picoseconds submitted_at_ps,
    Picoseconds eligible_at_ps,
    Picoseconds started_at_ps,
    Picoseconds finished_at_ps,
    Picoseconds completed_at_ps) {
    RnicProducerTaskLink link;
    link.task_id = task_id;
    link.producer_shape = shape;
    link.task_owner.kind = RnicSubmissionAgentKind::Gpu;
    link.task_owner.id = owner_id;
    link.submitted_at_ps = submitted_at_ps;
    link.eligible_at_ps = eligible_at_ps;
    link.started_at_ps = started_at_ps;
    link.finished_at_ps = finished_at_ps;
    link.completed_at_ps = completed_at_ps;
    return link;
}

void testProducerTaskLinks(TestRunner& test) {
    for (const auto& shape_and_owner : {
             std::pair{RnicProducerShape::CpuProxy, std::uint32_t{7202}},
             std::pair{RnicProducerShape::GpuInitiated, std::uint32_t{7103}}}) {
        const RnicProducerShape shape = shape_and_owner.first;
        const std::uint32_t owner_id = shape_and_owner.second;
        const std::string task_id = std::string("producer-") + toString(shape);
        const RnicProducerTaskLink link = producerTaskLink(
            shape, task_id, owner_id, 0, 0, 1000, 4000, 4000);
        RnicSubmissionRecord projected;
        const StudyRow row = runFixture(
            shape, 1, link, 16'000, &projected);
        test.check(
            row.invariants_valid && projected.producer_task.has_value(),
            "non-host producer projects its compute task link");
        if (projected.producer_task.has_value()) {
            const RnicProducerTaskLink& actual = *projected.producer_task;
            test.check(
                actual.task_id == task_id
                    && actual.producer_shape == shape
                    && sameAgent(actual.task_owner, link.task_owner)
                    && actual.submitted_at_ps == 0
                    && actual.eligible_at_ps == 0
                    && actual.started_at_ps == 1000
                    && actual.finished_at_ps == 4000
                    && actual.completed_at_ps == 4000
                    && projected.submitted_at_ps == 16'000,
                "producer task projection preserves identity and timestamps");
        }
    }

    RnicDevice gpu(submissionConfig(RnicProducerShape::GpuInitiated));
    test.check(
        gpu.postSend(fixtureRequest(0), 0).status == PostStatus::Accepted,
        "task-link atomicity fixture posts its WQE");
    const std::uint64_t generation = gpu.pcieFabric()->generation();
    RnicProducerTaskLink wrong_owner = producerTaskLink(
        RnicProducerShape::GpuInitiated,
        "wrong-owner",
        9999,
        0,
        0,
        1000,
        4000,
        4000);
    test.expectThrowAs<std::invalid_argument>(
        [&]() { static_cast<void>(gpu.ringDoorbell(16'000, wrong_owner)); },
        "producer task link rejects the wrong GPU owner");
    test.check(
        gpu.submissionRecords().empty()
            && gpu.unpublishedWqeCount() == 1
            && gpu.pcieFabric()->generation() == generation,
        "rejected task link preserves queue, record and fabric state");

    const std::vector<std::pair<std::string, RnicProducerTaskLink>>
        invalid_chronologies{
            {"eligibility before submission",
             producerTaskLink(
                 RnicProducerShape::GpuInitiated,
                 "eligibility-before-submission",
                 7103,
                 2000,
                 1000,
                 3000,
                 4000,
                 4000)},
            {"start before eligibility",
             producerTaskLink(
                 RnicProducerShape::GpuInitiated,
                 "start-before-eligibility",
                 7103,
                 0,
                 2000,
                 1000,
                 4000,
                 4000)},
            {"finish before start",
             producerTaskLink(
                 RnicProducerShape::GpuInitiated,
                 "finish-before-start",
                 7103,
                 0,
                 0,
                 3000,
                 2000,
                 4000)},
            {"completion before finish",
             producerTaskLink(
                 RnicProducerShape::GpuInitiated,
                 "completion-before-finish",
                 7103,
                 0,
                 0,
                 1000,
                 4000,
                 3000)},
        };
    for (const auto& [description, invalid] : invalid_chronologies) {
        test.expectThrowAs<std::invalid_argument>(
            [&]() { static_cast<void>(gpu.ringDoorbell(16'000, invalid)); },
            "producer task link rejects " + description);
        test.check(
            gpu.submissionRecords().empty()
                && gpu.unpublishedWqeCount() == 1
                && gpu.pcieFabric()->generation() == generation,
            description + " rejection is atomic");
    }

    RnicProducerTaskLink late = producerTaskLink(
        RnicProducerShape::GpuInitiated,
        "late-task",
        7103,
        0,
        0,
        1000,
        20'000,
        20'000);
    test.expectThrowAs<std::invalid_argument>(
        [&]() { static_cast<void>(gpu.ringDoorbell(16'000, late)); },
        "producer task completion cannot follow RNIC submission");
    test.check(
        gpu.submissionRecords().empty()
            && gpu.unpublishedWqeCount() == 1
            && gpu.pcieFabric()->generation() == generation,
        "late task rejection is atomic");
    test.check(
        gpu.ringDoorbell(16'000).wqe_count == 1,
        "explicit caller timestamp remains the non-host bypass");

    RnicDevice duplicate(submissionConfig(RnicProducerShape::GpuInitiated));
    const RnicProducerTaskLink reused = producerTaskLink(
        RnicProducerShape::GpuInitiated,
        "reused-producer-task",
        7103,
        0,
        0,
        1000,
        4000,
        4000);
    test.check(
        duplicate.postSend(fixtureRequest(0), 0).status
                == PostStatus::Accepted
            && duplicate.ringDoorbell(16'000, reused).wqe_count == 1,
        "producer task reuse fixture commits its first doorbell batch");
    test.check(
        duplicate.postSend(fixtureRequest(1), 16'000).status
            == PostStatus::Accepted,
        "producer task reuse fixture posts its second batch");
    const std::uint64_t duplicate_generation =
        duplicate.pcieFabric()->generation();
    test.expectThrowAsWithMessage<std::invalid_argument>(
        [&]() { static_cast<void>(duplicate.ringDoorbell(32'000, reused)); },
        "RNIC producer task identity was already linked",
        "producer task identity cannot be reused across doorbell batches");
    test.check(
        duplicate.submissionRecords().size() == 1
            && duplicate.unpublishedWqeCount() == 1
            && duplicate.pcieFabric()->generation() == duplicate_generation,
        "duplicate task rejection preserves the second batch atomically");

    const RnicProducerTaskLink fresh = producerTaskLink(
        RnicProducerShape::GpuInitiated,
        "fresh-producer-task",
        7103,
        16'000,
        16'000,
        17'000,
        20'000,
        20'000);
    test.check(
        duplicate.ringDoorbell(32'000, fresh).wqe_count == 1,
        "fresh producer identity commits the second doorbell batch");
    // The public path rejects reuse before record creation. Fault only the
    // read-only projection to exercise the defensive ledger invariant.
    auto& faulted_records =
        const_cast<std::vector<RnicSubmissionRecord>&>(
            duplicate.submissionRecords());
    const bool has_two_links = faulted_records.size() == 2
        && faulted_records[0].producer_task.has_value()
        && faulted_records[1].producer_task.has_value();
    test.check(
        has_two_links,
        "producer task invariant fixture has two linked batches");
    if (has_two_links) {
        const std::string second_task_id =
            faulted_records[1].producer_task->task_id;
        faulted_records[1].producer_task->task_id =
            faulted_records[0].producer_task->task_id;
        test.expectThrowAsWithMessage<std::logic_error>(
            [&]() { duplicate.validateInvariants(); },
            "RNIC producer task link spans doorbell batches",
            "submission invariant rejects one task identity across batches");
        faulted_records[1].producer_task->task_id = second_task_id;
        duplicate.validateInvariants();
    }

    RnicDevice host(submissionConfig(RnicProducerShape::HostCpuDriver));
    test.check(
        host.postSend(fixtureRequest(0), 0).status == PostStatus::Accepted,
        "host task-link rejection fixture posts its WQE");
    RnicProducerTaskLink host_link = producerTaskLink(
        RnicProducerShape::HostCpuDriver,
        "host-task",
        producerId(RnicProducerShape::HostCpuDriver),
        0,
        0,
        0,
        0,
        0);
    test.expectThrowAs<std::invalid_argument>(
        [&]() { static_cast<void>(host.ringDoorbell(0, host_link)); },
        "host CPU submission rejects a GPU task link");
    test.check(
        host.submissionRecords().empty() && host.unpublishedWqeCount() == 1,
        "host task-link rejection preserves its submission ledger");
}

RnicCqConsumerTaskLink cqConsumerTaskLink(
    RnicProducerShape shape,
    const std::string& task_id,
    std::uint64_t cqe_sequence,
    simllm::rnic::WqeId wqe_id,
    std::uint32_t consumer_id,
    std::uint32_t callback_instructions,
    Picoseconds submitted_at_ps,
    Picoseconds eligible_at_ps,
    Picoseconds started_at_ps,
    Picoseconds finished_at_ps,
    Picoseconds callback_completed_at_ps,
    Picoseconds completed_at_ps) {
    RnicCqConsumerTaskLink link;
    link.task_id = task_id;
    link.cqe_sequence = cqe_sequence;
    link.wqe_id = wqe_id;
    link.producer_shape = shape;
    link.consumer.kind = RnicSubmissionAgentKind::Gpu;
    link.consumer.id = consumer_id;
    link.callback_instructions = callback_instructions;
    link.submitted_at_ps = submitted_at_ps;
    link.eligible_at_ps = eligible_at_ps;
    link.started_at_ps = started_at_ps;
    link.finished_at_ps = finished_at_ps;
    link.callback_completed_at_ps = callback_completed_at_ps;
    link.completed_at_ps = completed_at_ps;
    return link;
}

Picoseconds advanceUntilCqVisible(
    RnicDevice& device,
    std::size_t expected_cqes,
    Picoseconds start_ps) {
    Picoseconds now_ps = start_ps;
    std::size_t iterations = 0;
    while (device.completionQueueDepth() < expected_cqes) {
        const std::optional<Picoseconds> next = device.nextEventTime();
        if (!next.has_value() || *next < now_ps || ++iterations > 1000) {
            throw std::logic_error("CQ-visibility fixture lost event progress");
        }
        now_ps = *next;
        static_cast<void>(device.progress(now_ps));
    }
    return now_ps;
}

void testCqConsumerTaskLinks(TestRunner& test) {
    RnicDevice gpu(submissionConfig(RnicProducerShape::GpuInitiated));
    test.check(
        gpu.postSend(fixtureRequest(0), 0).status == PostStatus::Accepted
            && gpu.postSend(fixtureRequest(1), 0).status == PostStatus::Accepted
            && gpu.ringDoorbell(0).wqe_count == 2,
        "GPU CQ-consumer fixture posts and doorbells two WQEs");
    const Picoseconds visible_ps = advanceUntilCqVisible(gpu, 2, 0);
    const std::uint64_t generation = gpu.pcieFabric()->generation();

    // C3: wrong GPU consumer owner ID rejected atomically.
    const std::vector<RnicCqConsumerTaskLink> wrong_consumer{
        cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated,
            "wrong-consumer",
            1,
            1,
            9999,
            2,
            visible_ps,
            visible_ps,
            visible_ps + 1000,
            visible_ps + 5000,
            visible_ps + 8000,
            visible_ps + 9000),
    };
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            static_cast<void>(
                gpu.pollCompletionQueue(1, visible_ps + 16'000, wrong_consumer));
        },
        "GPU CQ consumer rejects wrong consumer owner ID");
    test.check(
        gpu.completionQueueDepth() == 2
            && gpu.cqConsumptionRecords().empty()
            && gpu.pcieFabric()->generation() == generation,
        "wrong consumer rejection preserves CQ and ledger state");

    // C4 & C5: mismatched cqe_sequence and wqe_id rejected atomically.
    const std::vector<RnicCqConsumerTaskLink> wrong_cqe_seq{
        cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated,
            "wrong-cqe-seq",
            99,
            1,
            8103,
            2,
            visible_ps,
            visible_ps,
            visible_ps,
            visible_ps + 4000,
            visible_ps + 8000,
            visible_ps + 9000),
    };
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            static_cast<void>(
                gpu.pollCompletionQueue(1, visible_ps + 16'000, wrong_cqe_seq));
        },
        "GPU CQ consumer rejects mismatched cqe_sequence");
    const std::vector<RnicCqConsumerTaskLink> wrong_wqe_id{
        cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated,
            "wrong-wqe-id",
            1,
            99,
            8103,
            2,
            visible_ps,
            visible_ps,
            visible_ps,
            visible_ps + 4000,
            visible_ps + 8000,
            visible_ps + 9000),
    };
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            static_cast<void>(
                gpu.pollCompletionQueue(1, visible_ps + 16'000, wrong_wqe_id));
        },
        "GPU CQ consumer rejects mismatched wqe_id");

    // C6: submitted_at_ps < cqe.visible_at_ps rejected atomically.
    const Picoseconds first_visible_ps =
        gpu.wqe(1).timeline.cqe_visible_at_ps.value_or(0);
    test.check(first_visible_ps > 0, "first CQE has positive visibility timestamp");
    if (first_visible_ps > 0) {
        const std::vector<RnicCqConsumerTaskLink> pre_visible{
            cqConsumerTaskLink(
                RnicProducerShape::GpuInitiated,
                "pre-visible",
                1,
                1,
                8103,
                2,
                first_visible_ps - 1,
                visible_ps,
                visible_ps,
                visible_ps + 4000,
                visible_ps + 8000,
                visible_ps + 9000),
        };
        test.expectThrowAs<std::invalid_argument>(
            [&]() {
                static_cast<void>(
                    gpu.pollCompletionQueue(1, visible_ps + 16'000, pre_visible));
            },
            "GPU CQ consumer rejects consumption before CQE visibility");
    }

    // C7: non-monotonic timestamps rejected atomically.
    const std::vector<RnicCqConsumerTaskLink> non_monotonic{
        cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated,
            "non-monotonic",
            1,
            1,
            8103,
            2,
            visible_ps,
            visible_ps,
            visible_ps + 5000,
            visible_ps + 4000,
            visible_ps + 8000,
            visible_ps + 9000),
    };
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            static_cast<void>(
                gpu.pollCompletionQueue(1, visible_ps + 16'000, non_monotonic));
        },
        "GPU CQ consumer rejects non-monotonic timestamps");

    // C9: link count mismatch against visible CQEs rejected atomically.
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            static_cast<void>(
                gpu.pollCompletionQueue(2, visible_ps + 16'000, wrong_wqe_id));
        },
        "GPU CQ consumer rejects link-count mismatch against visible CQEs");
    test.check(
        gpu.completionQueueDepth() == 2 && gpu.cqConsumptionRecords().empty(),
        "all atomic rejections preserved both visible CQEs");

    // Valid first-CQE poll, then C8 duplicate task reuse on second CQE.
    const std::vector<RnicCqConsumerTaskLink> first_valid{
        cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated,
            "cq-task-0",
            1,
            1,
            8103,
            6,
            visible_ps,
            visible_ps,
            visible_ps + 1000,
            visible_ps + 5000,
            visible_ps + 12'000,
            visible_ps + 13'000),
    };
    test.check(
        gpu.pollCompletionQueue(1, visible_ps + 16'000, first_valid).size() == 1
            && gpu.cqConsumptionRecords().size() == 1
            && gpu.cqConsumptionRecords()[0].consumer_task.has_value(),
        "valid GPU CQ consumer link commits first CQE");

    const std::vector<RnicCqConsumerTaskLink> reused_task{
        cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated,
            "cq-task-0",
            2,
            2,
            8103,
            6,
            visible_ps + 16'000,
            visible_ps + 16'000,
            visible_ps + 17'000,
            visible_ps + 20'000,
            visible_ps + 25'000,
            visible_ps + 26'000),
    };
    test.expectThrowAsWithMessage<std::invalid_argument>(
        [&]() {
            static_cast<void>(
                gpu.pollCompletionQueue(1, visible_ps + 32'000, reused_task));
        },
        "RNIC CQ consumer task identity was already linked",
        "CQ consumer task identity cannot span poll batches");
    test.check(
        gpu.completionQueueDepth() == 1 && gpu.cqConsumptionRecords().size() == 1,
        "duplicate CQ consumer task rejection preserves remaining CQE");

    const std::vector<RnicCqConsumerTaskLink> second_valid{
        cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated,
            "cq-task-1",
            2,
            2,
            8103,
            6,
            visible_ps + 16'000,
            visible_ps + 16'000,
            visible_ps + 17'000,
            visible_ps + 20'000,
            visible_ps + 25'000,
            visible_ps + 26'000),
    };
    test.check(
        gpu.pollCompletionQueue(1, visible_ps + 32'000, second_valid).size() == 1
            && gpu.cqConsumptionRecords().size() == 2,
        "fresh CQ consumer task commits second CQE");
    gpu.validateInvariants();

    // Fault-inject read-only ledger to verify cross-poll-batch invariant.
    auto& faulted = const_cast<std::vector<RnicCqConsumptionRecord>&>(
        gpu.cqConsumptionRecords());
    const std::string saved_id = faulted[1].consumer_task->task_id;
    faulted[1].consumer_task->task_id = faulted[0].consumer_task->task_id;
    test.expectThrowAsWithMessage<std::logic_error>(
        [&]() { gpu.validateInvariants(); },
        "RNIC CQ consumer task link spans poll batches",
        "ledger invariant rejects CQ consumer task spanning poll batches");
    faulted[1].consumer_task->task_id = saved_id;
    gpu.validateInvariants();

    // C1 & C2: HostCpuDriver and CpuProxy reject GPU CQ consumer links atomically.
    for (const RnicProducerShape non_gpu_cq :
         {RnicProducerShape::HostCpuDriver, RnicProducerShape::CpuProxy}) {
        RnicDevice dev(submissionConfig(non_gpu_cq));
        test.check(
            dev.postSend(fixtureRequest(0), 0).status == PostStatus::Accepted
                && dev.ringDoorbell(0).wqe_count == 1,
            "non-GPU CQ fixture posts and doorbells");
        const Picoseconds vis = advanceUntilCqVisible(dev, 1, 0);
        const std::vector<RnicCqConsumerTaskLink> bad_link{
            cqConsumerTaskLink(
                non_gpu_cq,
                "bad-non-gpu-cq",
                1,
                1,
                consumerId(non_gpu_cq),
                2,
                vis,
                vis,
                vis,
                vis,
                vis,
                vis),
        };
        test.expectThrowAs<std::invalid_argument>(
            [&]() {
                static_cast<void>(dev.pollCompletionQueue(1, vis + 1000, bad_link));
            },
            "non-GPU CQ consumer rejects GPU task link");
        test.check(
            dev.completionQueueDepth() == 1 && dev.cqConsumptionRecords().empty(),
            "non-GPU CQ rejection preserves visible CQE atomically");
    }
}

std::uint64_t parseUnsigned(const char* text, const char* name) {
    try {
        std::size_t consumed = 0;
        const std::string value(text);
        const std::uint64_t parsed = std::stoull(value, &consumed, 10);
        if (consumed != value.size()) {
            throw std::invalid_argument("trailing characters");
        }
        return parsed;
    } catch (const std::exception&) {
        throw std::invalid_argument(
            std::string("invalid unsigned ") + name);
    }
}

RnicProducerShape parseProducerShape(const std::string& value) {
    if (value == "cpu_proxy") {
        return RnicProducerShape::CpuProxy;
    }
    if (value == "gpu_initiated") {
        return RnicProducerShape::GpuInitiated;
    }
    if (value == "host_cpu_driver") {
        return RnicProducerShape::HostCpuDriver;
    }
    throw std::invalid_argument("invalid producer shape");
}

void printProducerLinkCsv(int argc, char** argv) {
    if (argc != 11) {
        throw std::invalid_argument(
            "producer-link mode requires shape, task, owner and six timestamps");
    }
    const RnicProducerShape shape = parseProducerShape(argv[2]);
    const std::string task_id(argv[3]);
    if (task_id.find_first_of(",\r\n") != std::string::npos) {
        throw std::invalid_argument("producer task identity is not CSV-safe");
    }
    const std::uint64_t owner = parseUnsigned(argv[4], "task owner");
    if (owner > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("producer task owner exceeds uint32");
    }
    const RnicProducerTaskLink link = producerTaskLink(
        shape,
        task_id,
        static_cast<std::uint32_t>(owner),
        parseUnsigned(argv[5], "submitted timestamp"),
        parseUnsigned(argv[6], "eligible timestamp"),
        parseUnsigned(argv[7], "started timestamp"),
        parseUnsigned(argv[8], "finished timestamp"),
        parseUnsigned(argv[9], "completed timestamp"));
    const Picoseconds record_submitted_at_ps = parseUnsigned(
        argv[10], "record submission timestamp");
    RnicSubmissionRecord projected;
    const StudyRow row = runFixture(
        shape, 1, link, record_submitted_at_ps, &projected);
    if (!projected.producer_task.has_value()) {
        throw std::logic_error("producer-link fixture lost its task projection");
    }
    const RnicProducerTaskLink& actual = *projected.producer_task;
    std::cout
        << "producer_shape,task_id,task_owner_kind,task_owner_id,"
           "task_submitted_at_ps,task_eligible_at_ps,task_started_at_ps,"
           "task_finished_at_ps,task_completed_at_ps,record_submitted_at_ps,"
           "linked_records,invariants_valid\n"
        << toString(shape) << ',' << actual.task_id << ','
        << toString(actual.task_owner.kind) << ',' << actual.task_owner.id
        << ',' << actual.submitted_at_ps << ',' << actual.eligible_at_ps
        << ',' << actual.started_at_ps << ',' << actual.finished_at_ps
        << ',' << actual.completed_at_ps << ',' << projected.submitted_at_ps
        << ",1," << static_cast<int>(row.invariants_valid) << '\n';
}

void printCqConsumerLinkCsv(int argc, char** argv) {
    if (argc != 14) {
        throw std::invalid_argument(
            "cq-consumer-link mode requires shape, cqe_count, task_id, "
            "consumer_id, callback_insts and seven offset timestamps");
    }
    const RnicProducerShape shape = parseProducerShape(argv[2]);
    const std::size_t cqe_count = static_cast<std::size_t>(
        parseUnsigned(argv[3], "cqe_count"));
    if (cqe_count == 0 || cqe_count > 16) {
        throw std::invalid_argument("cqe_count must be in [1, 16]");
    }
    const std::string task_id(argv[4]);
    if (task_id.empty()
        || task_id.find_first_of(",\r\n") != std::string::npos) {
        throw std::invalid_argument("CQ consumer task identity is not CSV-safe");
    }
    const std::uint64_t consumer_override =
        parseUnsigned(argv[5], "consumer_id");
    if (consumer_override > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("consumer_id exceeds uint32");
    }
    const std::uint64_t callback_insts =
        parseUnsigned(argv[6], "callback_instructions");
    if (callback_insts > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("callback_instructions exceeds uint32");
    }
    const Picoseconds submitted_off = parseUnsigned(argv[7], "submitted_offset");
    const Picoseconds eligible_off = parseUnsigned(argv[8], "eligible_offset");
    const Picoseconds started_off = parseUnsigned(argv[9], "started_offset");
    const Picoseconds finished_off = parseUnsigned(argv[10], "finished_offset");
    const Picoseconds cb_done_off =
        parseUnsigned(argv[11], "callback_completed_offset");
    const Picoseconds completed_off =
        parseUnsigned(argv[12], "completed_offset");
    const Picoseconds poll_off = parseUnsigned(argv[13], "poll_offset");

    RnicDeviceConfig cfg = submissionConfig(shape);
    if (consumer_override != 0) {
        cfg.submission.cq_consumer_id =
            static_cast<std::uint32_t>(consumer_override);
    }
    RnicDevice device(cfg);
    for (std::size_t idx = 0; idx < cqe_count; ++idx) {
        if (device.postSend(fixtureRequest(idx), 0).status
            != PostStatus::Accepted) {
            throw std::logic_error("cq-consumer-link post failed");
        }
    }
    if (device.ringDoorbell(0).wqe_count != cqe_count) {
        throw std::logic_error("cq-consumer-link doorbell failed");
    }
    const Picoseconds visible_ps = advanceUntilCqVisible(device, cqe_count, 0);
    const Picoseconds poll_at_ps = visible_ps + poll_off;
    std::vector<CompletionEntry> polled;
    if (task_id == "none") {
        polled = device.pollCompletionQueue(cqe_count, poll_at_ps);
    } else {
        std::vector<RnicCqConsumerTaskLink> links;
        links.reserve(cqe_count);
        for (std::size_t idx = 0; idx < cqe_count; ++idx) {
            links.push_back(cqConsumerTaskLink(
                shape,
                task_id,
                idx + 1U,
                idx + 1U,
                cfg.submission.cq_consumer_id,
                static_cast<std::uint32_t>(callback_insts),
                visible_ps + submitted_off,
                visible_ps + eligible_off,
                visible_ps + started_off,
                visible_ps + finished_off,
                visible_ps + cb_done_off,
                visible_ps + completed_off));
        }
        polled = device.pollCompletionQueue(cqe_count, poll_at_ps, links);
    }
    device.validateInvariants();
    const auto& consumptions = device.cqConsumptionRecords();
    if (polled.size() != cqe_count || consumptions.size() != cqe_count) {
        throw std::logic_error("cq-consumer-link poll count mismatch");
    }
    std::cout
        << "producer_shape,cqe_sequence,wqe_id,poll_batch_id,consumer_kind,"
           "consumer_id,cq_endpoint,doorbell_seen_at_ps,"
           "network_accepted_at_ps,transport_retired_at_ps,visible_at_ps,"
           "consumed_at_ps,linked,task_id,callback_instructions,"
           "task_completed_at_ps,invariants_valid\n";
    for (const RnicCqConsumptionRecord& rec : consumptions) {
        const auto& tl = device.wqe(rec.wqe_id).timeline;
        const bool has_link = rec.consumer_task.has_value();
        std::cout
            << toString(shape) << ',' << rec.cqe_sequence << ',' << rec.wqe_id
            << ',' << rec.poll_batch_id << ',' << toString(rec.consumer.kind)
            << ',' << rec.consumer.id << ',' << endpointName(rec.cq_endpoint)
            << ',' << tl.doorbell_seen_at_ps.value_or(0) << ','
            << tl.network_accepted_at_ps.value_or(0) << ','
            << tl.transport_retired_at_ps.value_or(0) << ','
            << rec.visible_at_ps << ',' << rec.consumed_at_ps << ','
            << static_cast<int>(has_link) << ','
            << (has_link ? rec.consumer_task->task_id : "none") << ','
            << (has_link ? rec.consumer_task->callback_instructions : 0U) << ','
            << (has_link ? rec.consumer_task->completed_at_ps : 0ULL) << ",1\n";
    }
}

void printCqRefusalJson() {
    auto emit_item = [](const char* id,
                        bool held,
                        const char* err_type,
                        const std::string& msg,
                        bool atomic,
                        bool comma) {
        std::cout << "  {\"id\":\"" << id << "\",\"held\":"
                  << (held ? "true" : "false") << ",\"error_type\":\""
                  << err_type << "\",\"message\":\"" << msg
                  << "\",\"atomic_preserved\":" << (atomic ? "true" : "false")
                  << "}" << (comma ? "," : "") << '\n';
    };

    std::cout << "[\n";

    // C1 & C2: HostCpuDriver and CpuProxy reject GPU CQ consumer links.
    for (const auto& [cid, shape] : {
             std::pair{
                 "C1_host_cpu_driver_rejects_gpu_cq_consumer_link_atomically",
                 RnicProducerShape::HostCpuDriver},
             std::pair{
                 "C2_cpu_proxy_rejects_gpu_cq_consumer_link_atomically",
                 RnicProducerShape::CpuProxy}}) {
        RnicDevice dev(submissionConfig(shape));
        static_cast<void>(dev.postSend(fixtureRequest(0), 0));
        static_cast<void>(dev.ringDoorbell(0));
        const Picoseconds vis = advanceUntilCqVisible(dev, 1, 0);
        const std::vector<RnicCqConsumerTaskLink> bad{
            cqConsumerTaskLink(
                shape, "bad", 1, 1, consumerId(shape), 2,
                vis, vis, vis, vis, vis, vis)};
        bool held = false;
        std::string msg;
        try {
            static_cast<void>(dev.pollCompletionQueue(1, vis + 1000, bad));
        } catch (const std::invalid_argument& err) {
            held = true;
            msg = err.what();
        }
        const bool atomic =
            dev.completionQueueDepth() == 1 && dev.cqConsumptionRecords().empty();
        emit_item(cid, held && atomic, "std::invalid_argument", msg, atomic, true);
    }

    RnicDeviceConfig cfg = submissionConfig(RnicProducerShape::GpuInitiated);
    cfg.submission.cq_consumer_id = 7303;
    RnicDevice gpu(cfg);
    static_cast<void>(gpu.postSend(fixtureRequest(0), 0));
    static_cast<void>(gpu.postSend(fixtureRequest(1), 0));
    static_cast<void>(gpu.ringDoorbell(0));
    const Picoseconds vis2 = advanceUntilCqVisible(gpu, 2, 0);
    const Picoseconds vis1 = gpu.wqe(1).timeline.cqe_visible_at_ps.value_or(0);

    auto check_gpu_reject = [&](const char* cid,
                                std::size_t max_entries,
                                const std::vector<RnicCqConsumerTaskLink>& links) {
        bool held = false;
        std::string msg;
        try {
            static_cast<void>(
                gpu.pollCompletionQueue(max_entries, vis2 + 16'000, links));
        } catch (const std::invalid_argument& err) {
            held = true;
            msg = err.what();
        }
        const bool atomic =
            gpu.completionQueueDepth() == 2 && gpu.cqConsumptionRecords().empty();
        emit_item(cid, held && atomic, "std::invalid_argument", msg, atomic, true);
    };

    check_gpu_reject(
        "C3_wrong_gpu_consumer_owner_id_rejected_atomically",
        1,
        {cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated, "c3", 1, 1, 9999, 2,
            vis1, vis1, vis1, vis1 + 4000, vis1 + 8000, vis1 + 9000)});
    check_gpu_reject(
        "C4_mismatched_cqe_sequence_rejected_atomically",
        1,
        {cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated, "c4", 99, 1, 7303, 2,
            vis1, vis1, vis1, vis1 + 4000, vis1 + 8000, vis1 + 9000)});
    check_gpu_reject(
        "C5_mismatched_wqe_id_rejected_atomically",
        1,
        {cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated, "c5", 1, 99, 7303, 2,
            vis1, vis1, vis1, vis1 + 4000, vis1 + 8000, vis1 + 9000)});
    check_gpu_reject(
        "C6_consumer_submitted_before_cqe_visible_rejected_atomically",
        1,
        {cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated, "c6", 1, 1, 7303, 2,
            vis1 - 1, vis1, vis1, vis1 + 4000, vis1 + 8000, vis1 + 9000)});
    check_gpu_reject(
        "C7_nonmonotonic_consumer_task_timestamps_rejected_atomically",
        1,
        {cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated, "c7", 1, 1, 7303, 2,
            vis1, vis1, vis1 + 5000, vis1 + 4000, vis1 + 8000, vis1 + 9000)});
    check_gpu_reject(
        "C9_link_count_mismatch_with_visible_cqes_rejected_atomically",
        2,
        {cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated, "c9", 1, 1, 7303, 2,
            vis1, vis1, vis1, vis1 + 4000, vis1 + 8000, vis1 + 9000)});

    // C8: public duplicate across polls + fault-injected ledger invariant.
    static_cast<void>(gpu.pollCompletionQueue(
        1,
        vis2 + 16'000,
        {cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated, "dup-task", 1, 1, 7303, 6,
            vis1, vis1, vis1, vis1 + 12'000, vis1 + 12'000, vis1 + 13'000)}));
    bool pub_dup = false;
    std::string dup_msg;
    try {
        static_cast<void>(gpu.pollCompletionQueue(
            1,
            vis2 + 32'000,
            {cqConsumerTaskLink(
                RnicProducerShape::GpuInitiated, "dup-task", 2, 2, 7303, 6,
                vis2 + 16'000, vis2 + 16'000, vis2 + 16'000,
                vis2 + 28'000, vis2 + 28'000, vis2 + 29'000)}));
    } catch (const std::invalid_argument& err) {
        pub_dup = true;
        dup_msg = err.what();
    }
    const bool dup_atomic =
        gpu.completionQueueDepth() == 1 && gpu.cqConsumptionRecords().size() == 1;
    static_cast<void>(gpu.pollCompletionQueue(
        1,
        vis2 + 32'000,
        {cqConsumerTaskLink(
            RnicProducerShape::GpuInitiated, "fresh-task", 2, 2, 7303, 6,
            vis2 + 16'000, vis2 + 16'000, vis2 + 16'000,
            vis2 + 28'000, vis2 + 28'000, vis2 + 29'000)}));
    auto& faulted = const_cast<std::vector<RnicCqConsumptionRecord>&>(
        gpu.cqConsumptionRecords());
    const std::string orig_id = faulted[1].consumer_task->task_id;
    faulted[1].consumer_task->task_id = faulted[0].consumer_task->task_id;
    bool inv_dup = false;
    try {
        gpu.validateInvariants();
    } catch (const std::logic_error&) {
        inv_dup = true;
    }
    faulted[1].consumer_task->task_id = orig_id;
    gpu.validateInvariants();
    emit_item(
        "C8_duplicate_task_cqe_link_across_polls_and_fault_injected_ledger_rejected",
        pub_dup && dup_atomic && inv_dup,
        "std::invalid_argument+std::logic_error",
        dup_msg,
        dup_atomic,
        false);

    std::cout << "]\n";
}

std::vector<StudyRow> studyRows() {
    std::vector<StudyRow> rows;
    for (const RnicProducerShape shape : {
             RnicProducerShape::HostCpuDriver,
             RnicProducerShape::CpuProxy,
             RnicProducerShape::GpuInitiated}) {
        for (const std::size_t batch : {std::size_t{1}, std::size_t{4}}) {
            rows.push_back(runFixture(shape, batch));
        }
    }
    return rows;
}

void printStudyCsv(const std::vector<StudyRow>& rows) {
    std::cout
        << "producer_shape,batch_size,producer_kind,producer_id,"
           "descriptor_writer_kind,descriptor_writer_id,"
           "descriptor_queue_endpoint,sq_endpoint,cq_endpoint,"
           "doorbell_endpoint,data_endpoint,uar_mapping_owner,"
           "cq_consumer_kind,cq_consumer_id,rnic_requester_id,qpn,"
           "submission_records,cq_consumption_records,completed_wqes,"
           "qpc_fetches,qpc_icm_transactions,qpc_mkey_events,"
           "qpc_mpt_events,qpc_mtt_events,data_mkey_events,"
           "data_mpt_events,data_mtt_events,qpc_stays_host_icm,"
           "exactly_one_cq_consumer,identities_separate_from_qpn,"
           "invariants_valid\n";
    for (const StudyRow& row : rows) {
        const RnicSubmissionProfile& profile = row.profile;
        std::cout << toString(row.producer_shape) << ',' << row.batch_size
                  << ',' << toString(profile.producer.kind) << ','
                  << profile.producer.id << ','
                  << (profile.descriptor_writer.has_value()
                          ? toString(profile.descriptor_writer->kind)
                          : "none")
                  << ','
                  << (profile.descriptor_writer.has_value()
                          ? profile.descriptor_writer->id
                          : 0)
                  << ','
                  << (profile.descriptor_queue_endpoint.has_value()
                          ? endpointName(*profile.descriptor_queue_endpoint)
                          : "none")
                  << ',' << endpointName(profile.queue_endpoint) << ','
                  << endpointName(profile.queue_endpoint) << ','
                  << endpointName(profile.queue_endpoint) << ','
                  << endpointName(row.data_endpoint) << ','
                  << toString(profile.uar_mapping_owner) << ','
                  << toString(profile.cq_consumer.kind) << ','
                  << profile.cq_consumer.id << ','
                  << profile.rnic_requester_id << ',' << kQpn << ','
                  << row.submission_records << ','
                  << row.cq_consumption_records << ',' << row.completed_wqes
                  << ',' << row.qpc_fetches << ','
                  << row.qpc_icm_transactions << ',' << row.qpc_mkey_events
                  << ',' << row.qpc_mpt_events << ',' << row.qpc_mtt_events
                  << ',' << row.data_mkey_events << ',' << row.data_mpt_events
                  << ',' << row.data_mtt_events << ','
                  << static_cast<int>(row.qpc_stays_host_icm) << ','
                  << static_cast<int>(row.exactly_one_cq_consumer) << ','
                  << static_cast<int>(row.identities_separate_from_qpn) << ','
                  << static_cast<int>(row.invariants_valid) << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2
            && std::string(argv[1]) == "--producer-link-csv") {
            printProducerLinkCsv(argc, argv);
            return 0;
        }
        if (argc >= 2
            && std::string(argv[1]) == "--cq-consumer-link-csv") {
            printCqConsumerLinkCsv(argc, argv);
            return 0;
        }
        if (argc == 2
            && std::string(argv[1]) == "--cq-refusal-json") {
            printCqRefusalJson();
            return 0;
        }
        const std::vector<StudyRow> rows = studyRows();
        if (argc == 2 && std::string(argv[1]) == "--study-csv") {
            printStudyCsv(rows);
            return 0;
        }
        if (argc != 1) {
            std::cerr
                << "usage: simllm_rnic_submission_test [--study-csv | "
                   "--producer-link-csv <shape> <task> <owner> <submitted> "
                   "<eligible> <started> <finished> <completed> <record>]\n";
            return 2;
        }

        TestRunner test;
        for (const StudyRow& row : rows) {
            checkStudyRow(test, row);
        }
        testValidationAndAtomicity(test);
        testDefaultAndSessionSchema(test);
        testProducerTaskLinks(test);
        testCqConsumerTaskLinks(test);
        if (test.failures() != 0) {
            std::cerr << test.failures() << " submission checks failed\n";
            return 1;
        }
        std::cout << "RNIC submission checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "unexpected submission failure: " << error.what() << '\n';
        return 1;
    }
}
