#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fake_network.h"
#include "simllm/rnic/gpu_device.h"
#include "simllm/rnic/session_record.h"

namespace {

using simllm::rnic::CompletionEntry;
using simllm::rnic::CompletionStatus;
using simllm::rnic::GpuDevice;
using simllm::rnic::GpuDeviceAttachments;
using simllm::rnic::GpuDeviceConfig;
using simllm::rnic::HostMemoryAllocation;
using simllm::rnic::HostMemoryObjectKind;
using simllm::rnic::HostMemoryOwnerKind;
using simllm::rnic::PcieAnalyticalDelayKind;
using simllm::rnic::PcieAnalyticalDelayProfile;
using simllm::rnic::PcieEndpointKind;
using simllm::rnic::PcieFabric;
using simllm::rnic::PcieFabricConfig;
using simllm::rnic::PcieGeneration;
using simllm::rnic::PciePathConfig;
using simllm::rnic::Picoseconds;
using simllm::rnic::PostStatus;
using simllm::rnic::RnicAuthorityAudit;
using simllm::rnic::RnicAuthoritySelection;
using simllm::rnic::RnicCompletionCsvRow;
using simllm::rnic::RnicDevice;
using simllm::rnic::RnicDeviceAttachments;
using simllm::rnic::RnicDeviceConfig;
using simllm::rnic::RnicHardwareMode;
using simllm::rnic::RnicProducerShape;
using simllm::rnic::RnicSessionConfigRecord;
using simllm::rnic::RnicSessionResultRecord;
using simllm::rnic::RnicWqeProjectionRecord;
using simllm::rnic::VirtualHostMemory;
using simllm::rnic::VirtualHostMemoryConfig;
using simllm::rnic::WqeId;
using simllm::rnic::WorkRequest;
using simllm::rnic::defaultPcieFabricConfig;
using simllm::rnic::effectiveHardwareConfigSha256;
using simllm::rnic::makeBypassSessionConfigRecord;
using simllm::rnic::makeBypassSessionResultRecord;
using simllm::rnic::makeStructuralSessionConfigRecord;
using simllm::rnic::projectStructuralSessionResult;
using simllm::rnic::renderEffectiveHardwareConfigJson;
using simllm::rnic::renderRnicBookkeepingProjectionJson;
using simllm::rnic::renderRnicCompletionCsv;
using simllm::rnic::renderRnicSessionConfigJson;
using simllm::rnic::renderRnicSessionResultJson;
using simllm::rnic::rnicSha256Hex;
using simllm::rnic::validateRnicSessionConfigRecord;
using simllm::rnic::testing::FakeNetworkPort;
using Mutation = std::function<void(RnicDeviceConfig&)>;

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
            check(
                false,
                message + "; wrong exception type: " + error.what());
        } catch (...) {
            check(false, message + "; wrong non-standard exception type");
        }
    }

    int failures() const noexcept { return failures_; }

private:
    int failures_{0};
};

struct SensitivityCase {
    SensitivityCase(
        std::string group_value,
        std::string field_value,
        Mutation mutate_value,
        Mutation prepare_value = {},
        bool baseline_shared_value = false,
        bool changed_shared_value = false)
        : group(std::move(group_value)),
          field(std::move(field_value)),
          mutate(std::move(mutate_value)),
          prepare(std::move(prepare_value)),
          baseline_shared(baseline_shared_value),
          changed_shared(changed_shared_value) {}

    std::string group;
    std::string field;
    Mutation mutate;
    Mutation prepare;
    bool baseline_shared{false};
    bool changed_shared{false};
};

struct CompletedFixture {
    RnicSessionConfigRecord config;
    RnicSessionResultRecord result;
    std::string config_json;
    std::string result_json;
    std::string bookkeeping_json;
    std::string completion_csv;
};

#ifndef SIMLLM_RNIC_SESSION_RECORD_EMBEDDED
std::string jsonString(const std::string& value) {
    std::ostringstream output;
    output << '"';
    for (const unsigned char character : value) {
        switch (character) {
        case '"':
            output << "\\\"";
            break;
        case '\\':
            output << "\\\\";
            break;
        case '\n':
            output << "\\n";
            break;
        case '\r':
            output << "\\r";
            break;
        case '\t':
            output << "\\t";
            break;
        default:
            if (character < 0x20U) {
                output << "\\u00";
                constexpr char digits[] = "0123456789abcdef";
                output << digits[(character >> 4U) & 0xfU]
                       << digits[character & 0xfU];
            } else {
                output << static_cast<char>(character);
            }
        }
    }
    output << '"';
    return output.str();
}
#endif

RnicDeviceConfig scalarConfig(
    std::size_t sq_depth = 64,
    Picoseconds doorbell_service_ps = 0) {
    RnicDeviceConfig config;
    config.identity.qpn = 17;
    config.identity.policy_context_token = 9001;
    config.work_queue.sq_id = 41;
    config.work_queue.cq_id = 43;
    config.work_queue.source = 3;
    config.work_queue.qpn = config.identity.qpn;
    config.work_queue.policy_context_token =
        config.identity.policy_context_token;
    config.work_queue.sq_depth = sq_depth;
    config.work_queue.cq_depth = 64;
    config.work_queue.doorbell_service_ps = doorbell_service_ps;
    config.work_queue.wqe_fetch_service_ps = 11;
    config.work_queue.qpc_lookup_service_ps = 5;
    config.work_queue.scheduler_service_ps = 7;
    config.work_queue.cqe_write_service_ps = 13;
    return config;
}

RnicDeviceConfig dmaConfig() {
    RnicDeviceConfig config = scalarConfig();
    config.work_queue.doorbell_service_ps = 0;
    config.work_queue.wqe_fetch_service_ps = 0;
    config.work_queue.cqe_write_service_ps = 0;
    config.dma.enabled = true;
    config.dma.fabric = defaultPcieFabricConfig();
    PciePathConfig extra_mmio = config.dma.fabric.paths[0];
    extra_mmio.path_id = 3;
    PciePathConfig extra_host = config.dma.fabric.paths[1];
    extra_host.path_id = 4;
    config.dma.fabric.paths.push_back(extra_mmio);
    config.dma.fabric.paths.push_back(extra_host);
    return config;
}

std::string hashConfig(
    const RnicDeviceConfig& config,
    bool shared_fabric = false) {
    FakeNetworkPort network(8, 0);
    RnicDeviceAttachments attachments;
    if (config.network.enabled) {
        attachments.network_port = &network;
    }
    if (shared_fabric) {
        attachments.shared_pcie_fabric =
            std::make_shared<PcieFabric>(config.dma.fabric);
    }
    RnicDevice device(config, attachments);
    return effectiveHardwareConfigSha256(device);
}

void configureFixed(PcieAnalyticalDelayProfile& profile) {
    profile.kind = PcieAnalyticalDelayKind::Fixed;
    profile.incidence_probability_ppm = 500'000;
    profile.mean_ps = 20;
}

void configureGaussian(PcieAnalyticalDelayProfile& profile) {
    profile.kind = PcieAnalyticalDelayKind::Gaussian;
    profile.incidence_probability_ppm = 500'000;
    profile.mean_ps = 20;
    profile.standard_deviation_ps = 2;
}

void configureGaussianTail(PcieAnalyticalDelayProfile& profile) {
    profile.kind = PcieAnalyticalDelayKind::GaussianTailMixture;
    profile.incidence_probability_ppm = 500'000;
    profile.mean_ps = 20;
    profile.standard_deviation_ps = 2;
    profile.tail_probability_ppm = 100'000;
    profile.tail_mean_ps = 40;
    profile.tail_standard_deviation_ps = 4;
}

#ifndef SIMLLM_RNIC_SESSION_RECORD_EMBEDDED
std::string configJson(
    const RnicDeviceConfig& config,
    const std::string& session_id,
    const std::string& policy) {
    FakeNetworkPort network(8, 0);
    RnicDeviceAttachments attachments;
    if (config.network.enabled) {
        attachments.network_port = &network;
    }
    RnicDevice device(config, attachments);
    return renderRnicSessionConfigJson(
        makeStructuralSessionConfigRecord(
            session_id, policy, device));
}
#endif

std::vector<SensitivityCase> sensitivityCases() {
    return {
        {"scalar", "work_queue.sq_depth", [](auto& c) { c.work_queue.sq_depth = 32; }},
        {"scalar", "work_queue.cq_depth", [](auto& c) { c.work_queue.cq_depth = 32; }},
        {"scalar", "work_queue.doorbell_service_ps", [](auto& c) { c.work_queue.doorbell_service_ps += 1; }},
        {"scalar", "work_queue.wqe_fetch_service_ps", [](auto& c) { c.work_queue.wqe_fetch_service_ps += 1; }},
        {"scalar", "work_queue.qpc_lookup_service_ps", [](auto& c) { c.work_queue.qpc_lookup_service_ps += 1; }},
        {"scalar", "work_queue.scheduler_service_ps", [](auto& c) { c.work_queue.scheduler_service_ps += 1; }},
        {"scalar", "work_queue.cqe_write_service_ps", [](auto& c) { c.work_queue.cqe_write_service_ps += 1; }},
        {"scalar", "qpc.enabled", [](auto& c) { c.qpc.enabled = false; c.work_queue.qpc_lookup_service_ps = 0; }},
        {"scalar", "network.enabled", [](auto& c) { c.network.enabled = true; }},
        {"scalar", "dma.enabled.activation", [](auto& c) {
             c.dma.enabled = true;
             c.work_queue.doorbell_service_ps = 0;
             c.work_queue.wqe_fetch_service_ps = 0;
             c.work_queue.cqe_write_service_ps = 0;
         }},
        {"dma_binding", "pcie_uar_path_id", [](auto& c) { c.dma.work_queue.pcie_uar_path_id = 3; }},
        {"dma_binding", "pcie_doorbell_record_path_id", [](auto& c) { c.dma.work_queue.pcie_doorbell_record_path_id = 4; }},
        {"dma_binding", "pcie_sq_memory_path_id", [](auto& c) { c.dma.work_queue.pcie_sq_memory_path_id = 4; }},
        {"dma_binding", "pcie_cq_memory_path_id", [](auto& c) { c.dma.work_queue.pcie_cq_memory_path_id = 4; }},
        {"dma_binding", "pcie_submission_ordering_domain", [](auto& c) { c.dma.work_queue.pcie_submission_ordering_domain = 101; }},
        {"dma_binding", "pcie_completion_ordering_domain", [](auto& c) { c.dma.work_queue.pcie_completion_ordering_domain = 100; }},
        {"dma_binding", "pcie_doorbell_record_bytes", [](auto& c) { c.dma.work_queue.pcie_doorbell_record_bytes += 4; }},
        {"dma_binding", "pcie_uar_doorbell_bytes", [](auto& c) { c.dma.work_queue.pcie_uar_doorbell_bytes += 4; }},
        {"dma_binding", "pcie_wqe_bytes", [](auto& c) { c.dma.work_queue.pcie_wqe_bytes += 4; }},
        {"dma_binding", "pcie_cqe_bytes", [](auto& c) { c.dma.work_queue.pcie_cqe_bytes += 4; }},
        {"dma_binding", "pcie_uar_first_byte_offset", [](auto& c) { c.dma.work_queue.pcie_uar_first_byte_offset = 4; }},
        {"dma_binding", "pcie_doorbell_record_first_byte_offset", [](auto& c) { c.dma.work_queue.pcie_doorbell_record_first_byte_offset = 4; }},
        {"dma_binding", "pcie_sq_first_byte_offset", [](auto& c) { c.dma.work_queue.pcie_sq_first_byte_offset = 4; }},
        {"dma_binding", "pcie_cq_first_byte_offset", [](auto& c) { c.dma.work_queue.pcie_cq_first_byte_offset = 4; }},
        {"dma_binding", "shared_ordering_domain_namespace", [](auto& c) {
             c.dma.shared_ordering_domain_namespace = 18;
         }, [](auto& c) {
             c.dma.shared_ordering_domain_namespace = 17;
         }, true, true},
        {"dma_binding", "fabric_scope", [](auto&) {}, [](auto& c) {
             c.dma.work_queue.pcie_submission_ordering_domain = 35;
             c.dma.work_queue.pcie_completion_ordering_domain = 34;
         }, false, true},
        {"pcie_fabric", "generation", [](auto& c) { c.dma.fabric.generation = PcieGeneration::Gen4; }},
        {"pcie_fabric", "lane_count", [](auto& c) { c.dma.fabric.lane_count = 8; }},
        {"pcie_fabric", "max_payload_size_bytes", [](auto& c) { c.dma.fabric.max_payload_size_bytes = 128; }},
        {"pcie_fabric", "max_read_request_size_bytes", [](auto& c) { c.dma.fabric.max_read_request_size_bytes = 256; }},
        {"pcie_fabric", "read_completion_boundary_bytes", [](auto& c) { c.dma.fabric.read_completion_boundary_bytes = 128; }},
        {"pcie_fabric", "posted_write_overhead_bytes", [](auto& c) { ++c.dma.fabric.posted_write_overhead_bytes; }},
        {"pcie_fabric", "read_request_overhead_bytes", [](auto& c) { ++c.dma.fabric.read_request_overhead_bytes; }},
        {"pcie_fabric", "completion_overhead_bytes", [](auto& c) { ++c.dma.fabric.completion_overhead_bytes; }},
        {"pcie_fabric", "data_credit_unit_bytes", [](auto& c) { c.dma.fabric.data_credit_unit_bytes = 32; }},
        {"pcie_fabric", "host_to_device_credits.posted_header_credits", [](auto& c) { ++c.dma.fabric.host_to_device_credits.posted_header_credits; }},
        {"pcie_fabric", "host_to_device_credits.posted_data_credits", [](auto& c) { ++c.dma.fabric.host_to_device_credits.posted_data_credits; }},
        {"pcie_fabric", "host_to_device_credits.nonposted_header_credits", [](auto& c) { ++c.dma.fabric.host_to_device_credits.nonposted_header_credits; }},
        {"pcie_fabric", "host_to_device_credits.completion_header_credits", [](auto& c) { ++c.dma.fabric.host_to_device_credits.completion_header_credits; }},
        {"pcie_fabric", "host_to_device_credits.completion_data_credits", [](auto& c) { ++c.dma.fabric.host_to_device_credits.completion_data_credits; }},
        {"pcie_fabric", "device_to_host_credits.posted_header_credits", [](auto& c) { ++c.dma.fabric.device_to_host_credits.posted_header_credits; }},
        {"pcie_fabric", "device_to_host_credits.posted_data_credits", [](auto& c) { ++c.dma.fabric.device_to_host_credits.posted_data_credits; }},
        {"pcie_fabric", "device_to_host_credits.nonposted_header_credits", [](auto& c) { ++c.dma.fabric.device_to_host_credits.nonposted_header_credits; }},
        {"pcie_fabric", "device_to_host_credits.completion_header_credits", [](auto& c) { ++c.dma.fabric.device_to_host_credits.completion_header_credits; }},
        {"pcie_fabric", "device_to_host_credits.completion_data_credits", [](auto& c) { ++c.dma.fabric.device_to_host_credits.completion_data_credits; }},
        {"pcie_fabric", "max_outstanding_read_requests", [](auto& c) { --c.dma.fabric.max_outstanding_read_requests; }},
        {"pcie_fabric", "completion_buffer_bytes", [](auto& c) { c.dma.fabric.completion_buffer_bytes /= 2; }},
        {"pcie_fabric", "max_tlps_per_transaction", [](auto& c) { --c.dma.fabric.max_tlps_per_transaction; }},
        {"pcie_fabric", "credit_return_latency_ps", [](auto& c) { c.dma.fabric.credit_return_latency_ps = 1; }},
        {"pcie_fabric", "completion_buffer_release_latency_ps", [](auto& c) { c.dma.fabric.completion_buffer_release_latency_ps = 1; }},
        {"pcie_fabric", "analytical_seed", [](auto& c) { c.dma.fabric.analytical_seed = 1; }},
        {"pcie_fabric", "host_store_latency_ps", [](auto& c) { c.dma.fabric.host_store_latency_ps.samples_ps[0] = 1; }},
        {"pcie_fabric", "posted_write_visibility_latency_ps", [](auto& c) { c.dma.fabric.posted_write_visibility_latency_ps.samples_ps[0] = 1; }},
        {"pcie_fabric", "read_completion_latency_ps", [](auto& c) { c.dma.fabric.read_completion_latency_ps.samples_ps[0] = 1; }},
        {"pcie_path", "path_id", [](auto& c) { c.dma.fabric.paths[3].path_id = 5; }},
        {"pcie_path", "endpoint", [](auto& c) { c.dma.fabric.paths[3].endpoint = PcieEndpointKind::DeviceMemory; }},
        {"pcie_path", "enabled", [](auto& c) { c.dma.fabric.paths[3].enabled = false; }},
        {"pcie_path", "base_latency_ps", [](auto& c) { c.dma.fabric.paths[3].base_latency_ps = 1; }},
        {"analytical", "component.numa.activation", [](auto& c) { configureFixed(c.dma.fabric.paths[3].analytical_penalties.numa); }},
        {"analytical", "component.iommu.activation", [](auto& c) { configureFixed(c.dma.fabric.paths[3].analytical_penalties.iommu); }},
        {"analytical", "component.acs.activation", [](auto& c) { configureFixed(c.dma.fabric.paths[3].analytical_penalties.acs); }},
        {"analytical", "component.switch_path.activation", [](auto& c) { configureFixed(c.dma.fabric.paths[3].analytical_penalties.switch_path); }},
        {"analytical", "component.ddio_miss.activation", [](auto& c) { configureFixed(c.dma.fabric.paths[3].analytical_penalties.ddio_miss); }},
        {"analytical", "component.gpu_direct.activation", [](auto& c) { configureFixed(c.dma.fabric.paths[3].analytical_penalties.gpu_direct); }},
        {"analytical", "profile.gaussian.activation", [](auto& c) { configureGaussian(c.dma.fabric.paths[3].analytical_penalties.acs); }},
        {"analytical", "profile.gaussian_tail_mixture.activation", [](auto& c) { configureGaussianTail(c.dma.fabric.paths[3].analytical_penalties.acs); }},
        {"analytical", "profile.incidence_probability_ppm", [](auto& c) { ++c.dma.fabric.paths[3].analytical_penalties.acs.incidence_probability_ppm; }, [](auto& c) { configureGaussianTail(c.dma.fabric.paths[3].analytical_penalties.acs); }},
        {"analytical", "profile.mean_ps", [](auto& c) { ++c.dma.fabric.paths[3].analytical_penalties.acs.mean_ps; }, [](auto& c) { configureGaussianTail(c.dma.fabric.paths[3].analytical_penalties.acs); }},
        {"analytical", "profile.standard_deviation_ps", [](auto& c) { ++c.dma.fabric.paths[3].analytical_penalties.acs.standard_deviation_ps; }, [](auto& c) { configureGaussianTail(c.dma.fabric.paths[3].analytical_penalties.acs); }},
        {"analytical", "profile.tail_probability_ppm", [](auto& c) { ++c.dma.fabric.paths[3].analytical_penalties.acs.tail_probability_ppm; }, [](auto& c) { configureGaussianTail(c.dma.fabric.paths[3].analytical_penalties.acs); }},
        {"analytical", "profile.tail_mean_ps", [](auto& c) { ++c.dma.fabric.paths[3].analytical_penalties.acs.tail_mean_ps; }, [](auto& c) { configureGaussianTail(c.dma.fabric.paths[3].analytical_penalties.acs); }},
        {"analytical", "profile.tail_standard_deviation_ps", [](auto& c) { ++c.dma.fabric.paths[3].analytical_penalties.acs.tail_standard_deviation_ps; }, [](auto& c) { configureGaussianTail(c.dma.fabric.paths[3].analytical_penalties.acs); }},
    };
}

CompletedFixture structuralFixture() {
    RnicDeviceConfig config = scalarConfig(8, 37);
    RnicDevice device(config);
    RnicAuthorityAudit audit(
        RnicHardwareMode::Structural, {true, false});
    for (std::uint64_t index = 0; index < 2; ++index) {
        WorkRequest request;
        request.wr_id = 100 + index;
        request.flow_id = 200 + index;
        request.flow_tag = static_cast<std::uint32_t>(7 + index);
        request.destination = 4;
        request.payload_bytes = 4096 * (index + 1);
        const auto posted = device.postSend(request, 0);
        if (posted.status != PostStatus::Accepted) {
            throw std::logic_error("structural fixture post was rejected");
        }
        audit.noteNativePost();
    }
    device.ringDoorbell(0);
    std::vector<CompletionEntry> completions;
    Picoseconds now_ps = 0;
    std::size_t iterations = 0;
    while (device.hasPendingPhysicalWork()) {
        const std::optional<Picoseconds> next = device.nextEventTime();
        if (!next.has_value() || *next < now_ps || ++iterations > 100) {
            throw std::logic_error("structural fixture lost event progress");
        }
        now_ps = *next;
        device.progress(now_ps);
        std::vector<CompletionEntry> polled =
            device.pollCompletionQueue(8, now_ps);
        completions.insert(
            completions.end(), polled.begin(), polled.end());
    }
    std::vector<CompletionEntry> final_poll =
        device.pollCompletionQueue(8, now_ps);
    completions.insert(
        completions.end(), final_poll.begin(), final_poll.end());
    RnicSessionConfigRecord record =
        makeStructuralSessionConfigRecord(
            "session-structural", "rnic-nn", device);
    RnicSessionResultRecord result = projectStructuralSessionResult(
        record, device, completions, audit);
    return {
        record,
        result,
        renderRnicSessionConfigJson(record),
        renderRnicSessionResultJson(result),
        renderRnicBookkeepingProjectionJson(result),
        renderRnicCompletionCsv(result),
    };
}

CompletedFixture bypassFixture(const CompletedFixture& structural) {
    RnicSessionConfigRecord config = makeBypassSessionConfigRecord(
        "session-bypass", "rnic-nn-fluid");
    RnicAuthorityAudit audit(
        RnicHardwareMode::Bypass, {false, true});
    audit.noteLegacyMutation(4);
    std::vector<RnicWqeProjectionRecord> wqes = structural.result.wqes;
    std::vector<RnicCompletionCsvRow> rows =
        structural.result.completion_rows;
    for (RnicWqeProjectionRecord& wqe : wqes) {
        wqe.key.session_id = config.session_id;
    }
    for (RnicCompletionCsvRow& row : rows) {
        row.profile = config.transport_policy;
        row.rq_id = 47;
    }
    RnicSessionResultRecord result = makeBypassSessionResultRecord(
        config, audit, std::move(wqes), std::move(rows), true);
    return {
        config,
        result,
        renderRnicSessionConfigJson(config),
        renderRnicSessionResultJson(result),
        renderRnicBookkeepingProjectionJson(result),
        renderRnicCompletionCsv(result),
    };
}

void testSha256(TestRunner& test) {
    test.check(
        rnicSha256Hex("")
            == "e3b0c44298fc1c149afbf4c8996fb924"
               "27ae41e4649b934ca495991b7852b855",
        "SHA-256 empty-string oracle matches");
    test.check(
        rnicSha256Hex("abc")
            == "ba7816bf8f01cfea414140de5dae2223"
               "b00361a396177a9cb410ff61f20015ad",
        "SHA-256 abc oracle matches");
}

void testHashContract(TestRunner& test) {
    for (std::size_t sq_depth : {32U, 64U}) {
        for (Picoseconds doorbell : {0ULL, 1000ULL}) {
            RnicDeviceConfig config = scalarConfig(sq_depth, doorbell);
            config.network.enabled = true;
            FakeNetworkPort network(8, 0);
            RnicDeviceAttachments attachments;
            attachments.network_port = &network;
            RnicDevice device(config, attachments);
            const std::string expected =
                effectiveHardwareConfigSha256(device);
            for (const std::string policy : {
                     "rnic-nn", "rnic-cn", "dcqcn"}) {
                const auto record = makeStructuralSessionConfigRecord(
                    "session-" + policy, policy, device);
                test.check(
                    record.hardware_config_sha256 == expected,
                    "transport policy is excluded from hardware hash");
            }
        }
    }
    const std::string scalar_baseline = hashConfig(scalarConfig());
    RnicDeviceConfig identity = scalarConfig();
    identity.identity.qpn = 19;
    identity.work_queue.qpn = 19;
    identity.identity.policy_context_token = 9003;
    identity.work_queue.policy_context_token = 9003;
    identity.work_queue.sq_id = 51;
    identity.work_queue.cq_id = 53;
    identity.work_queue.source = 7;
    test.check(
        hashConfig(identity) == scalar_baseline,
        "correlation and queue identities are excluded from scalar hash");
    RnicDeviceConfig inert = scalarConfig();
    inert.dma.fabric.lane_count = 0;
    inert.dma.fabric.paths.clear();
    inert.dma.work_queue.pcie_wqe_bytes = 0;
    inert.dma.shared_ordering_domain_namespace = 99;
    test.check(
        hashConfig(inert) == scalar_baseline,
        "disabled DMA payload is excluded from scalar hash");

    const auto cases = sensitivityCases();
    test.check(cases.size() == 72, "sensitivity census has audited breadth");
    for (const SensitivityCase& item : cases) {
        RnicDeviceConfig baseline =
            item.group == "scalar" ? scalarConfig() : dmaConfig();
        if (item.prepare) {
            item.prepare(baseline);
        }
        RnicDeviceConfig changed = baseline;
        item.mutate(changed);
        test.check(
            hashConfig(baseline, item.baseline_shared)
                != hashConfig(changed, item.changed_shared),
            "effective mutation changes hash: " + item.field);
    }

    RnicDeviceConfig reordered = dmaConfig();
    std::swap(reordered.dma.fabric.paths[2], reordered.dma.fabric.paths[3]);
    test.check(
        hashConfig(reordered) == hashConfig(dmaConfig()),
        "path declaration order is excluded from hardware identity");
    RnicDeviceConfig disabled_path = dmaConfig();
    disabled_path.dma.fabric.paths[3].enabled = false;
    const std::string disabled_path_hash = hashConfig(disabled_path);
    disabled_path.dma.fabric.paths[3].endpoint =
        PcieEndpointKind::DeviceMemory;
    disabled_path.dma.fabric.paths[3].base_latency_ps = 99;
    configureFixed(
        disabled_path.dma.fabric.paths[3].analytical_penalties.numa);
    test.check(
        hashConfig(disabled_path) == disabled_path_hash,
        "disabled path payload is excluded from hardware identity");
    RnicDeviceConfig inert_nonposted_data = dmaConfig();
    ++inert_nonposted_data.dma.fabric.host_to_device_credits
         .nonposted_data_credits;
    ++inert_nonposted_data.dma.fabric.device_to_host_credits
         .nonposted_data_credits;
    test.check(
        hashConfig(inert_nonposted_data) == hashConfig(dmaConfig()),
        "unused nonposted-data credit pools are excluded from identity");
}

void testAuthorityExclusivity(TestRunner& test) {
    bool mutation_reached = false;
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            RnicAuthorityAudit invalid(
                RnicHardwareMode::Structural, {true, true});
            mutation_reached = true;
            invalid.noteNativePost();
        },
        "both authorities fail before audit mutation");
    test.check(
        !mutation_reached,
        "both-authority negative control did not reach mutation");
    test.expectThrowAs<std::invalid_argument>(
        []() {
            RnicAuthorityAudit invalid(
                RnicHardwareMode::Bypass, {false, false});
            (void)invalid;
        },
        "neither authority is rejected");
    RnicAuthorityAudit structural(
        RnicHardwareMode::Structural, {true, false});
    test.expectThrowAs<std::logic_error>(
        [&]() { structural.noteLegacyMutation(); },
        "structural mode rejects legacy mutation");
    test.check(
        structural.counters().legacy_mutations == 0
            && structural.counters().native_posts == 0,
        "failed structural misuse preserves audit counters");
    RnicAuthorityAudit bypass(
        RnicHardwareMode::Bypass, {false, true});
    test.expectThrowAs<std::logic_error>(
        [&]() { bypass.noteNativePost(); },
        "bypass mode rejects native post");
    test.check(
        bypass.counters().legacy_mutations == 0
            && bypass.counters().native_posts == 0,
        "failed bypass misuse preserves audit counters");
}

void testProjection(TestRunner& test) {
    const CompletedFixture structural = structuralFixture();
    const CompletedFixture bypass = bypassFixture(structural);
    test.check(
        structural.result.authority_counters.native_session_constructed == 1
            && structural.result.authority_counters.legacy_ledger_constructed == 0
            && structural.result.authority_counters.native_posts == 2
            && structural.result.authority_counters.legacy_mutations == 0,
        "structural result reports the frozen authority counter tuple");
    test.check(
        bypass.result.authority_counters.native_session_constructed == 0
            && bypass.result.authority_counters.legacy_ledger_constructed == 1
            && bypass.result.authority_counters.native_posts == 0
            && bypass.result.authority_counters.legacy_mutations == 4,
        "bypass result reports the frozen authority counter tuple");
    test.check(
        std::all_of(
            structural.result.completion_rows.begin(),
            structural.result.completion_rows.end(),
            [](const RnicCompletionCsvRow& row) {
                return !row.rq_id.has_value();
            }),
        "structural send projection does not invent an RQ");
    test.check(
        structural.completion_csv.find("\r") == std::string::npos
            && structural.completion_csv.rfind(
                "profile,flow_id,source,destination,tag,payload_bytes,",
                0)
                == 0,
        "completion projection uses pinned header and LF bytes");
    test.check(
        structural.config_json.find(
            "\"schema\":\"simllm-rnic-session-config-v1\"")
                != std::string::npos
            && structural.result_json.find(
                "\"schema\":\"simllm-rnic-session-result-v1\"")
                != std::string::npos
            && structural.bookkeeping_json.find(
                "\"schema\":\"simllm-rnic-bookkeeping-v1\"")
                != std::string::npos,
        "all native record surfaces are schema tagged");
    test.check(
        bypass.config_json.find(
            "\"authority\":\"AtlahsWqeLedger\"")
                != std::string::npos
            && bypass.config_json.find(
                "\"hardware_mode\":\"bypass\"")
                != std::string::npos
            && bypass.config_json.find(
                "\"hardware_config_sha256\":null")
            != std::string::npos,
        "bypass configuration is explicit and hashless");

    RnicSessionConfigRecord malformed_config = structural.config;
    malformed_config.effective_hardware_json = "null";
    malformed_config.hardware_config_sha256 = rnicSha256Hex("null");
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionConfigRecord(
                malformed_config);
        },
        "structural configuration rejects a non-object hash payload");
    const std::string null_modules =
        "{\"dma\":null,\"network\":null,\"qpc\":null,"
        "\"schema\":\"simllm-rnic-effective-hardware-v1\","
        "\"work_queue\":null}";
    malformed_config.effective_hardware_json = null_modules;
    malformed_config.hardware_config_sha256 =
        rnicSha256Hex(null_modules);
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionConfigRecord(
                malformed_config);
        },
        "structural configuration rejects null schema members");
    std::string zero_depth = *structural.config.effective_hardware_json;
    const std::string depth = "\"sq_depth\":8";
    const std::size_t depth_position = zero_depth.find(depth);
    if (depth_position == std::string::npos) {
        test.check(false, "structural fixture exposes its SQ-depth field");
    } else {
        zero_depth.replace(
            depth_position, depth.size(), "\"sq_depth\":0");
        malformed_config.effective_hardware_json = zero_depth;
        malformed_config.hardware_config_sha256 =
            rnicSha256Hex(zero_depth);
        test.expectThrowAs<std::invalid_argument>(
            [&]() {
                simllm::rnic::validateRnicSessionConfigRecord(
                    malformed_config);
            },
            "structural configuration rejects impossible queue depth");
    }

    RnicSessionResultRecord timestamp_drift = structural.result;
    ++timestamp_drift.completion_rows[0].completion_time_ps;
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionResultRecord(
                timestamp_drift);
        },
        "completion timestamp drift is rejected");
    RnicSessionResultRecord duplicate = structural.result;
    duplicate.wqes[1].key = duplicate.wqes[0].key;
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionResultRecord(duplicate);
        },
        "duplicate stable key is rejected");
    RnicSessionResultRecord invented_rq = structural.result;
    invented_rq.completion_rows[0].rq_id = 99;
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionResultRecord(invented_rq);
        },
        "structural send RQ fabrication is rejected");
    RnicSessionResultRecord wrong_bypass_count = bypass.result;
    wrong_bypass_count.authority_counters.legacy_mutations = 0;
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionResultRecord(
                wrong_bypass_count);
        },
        "bypass mutations reconcile with its WQE count");
    RnicSessionResultRecord nonmonotonic = structural.result;
    nonmonotonic.wqes[0].timeline.qpc_ready_at_ps = 0;
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionResultRecord(nonmonotonic);
        },
        "nonmonotonic WQE projection is rejected");
    RnicSessionResultRecord half_packet_extent = structural.result;
    half_packet_extent.wqes[0].timeline.first_packet_at_ps =
        half_packet_extent.wqes[0].timeline.network_accepted_at_ps;
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionResultRecord(
                half_packet_extent);
        },
        "packet timestamps must appear as a pair");
    RnicSessionResultRecord packet_without_acceptance = structural.result;
    packet_without_acceptance.wqes[0].timeline.network_accepted_at_ps.reset();
    packet_without_acceptance.wqes[0].timeline.first_packet_at_ps =
        packet_without_acceptance.wqes[0].timeline.network_outcome_at_ps;
    packet_without_acceptance.wqes[0].timeline.last_packet_at_ps =
        packet_without_acceptance.wqes[0].timeline.network_outcome_at_ps;
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionResultRecord(
                packet_without_acceptance);
        },
        "packet timestamps require network acceptance");
    RnicSessionResultRecord impossible_state = structural.result;
    impossible_state.wqes[0].state = simllm::rnic::WqeState::Posted;
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionResultRecord(
                impossible_state);
        },
        "quiescent projection requires a terminal WQE state");
    RnicSessionResultRecord false_unsignaled = structural.result;
    false_unsignaled.wqes[0].signaled = false;
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionResultRecord(
                false_unsignaled);
        },
        "unsignaled projection cannot carry CQ sequences");

    RnicSessionResultRecord separate_cqs = bypass.result;
    RnicWqeProjectionRecord& second_wqe = separate_cqs.wqes[1];
    second_wqe.cq_id = separate_cqs.wqes[0].cq_id + 1;
    second_wqe.cqe_sequence = separate_cqs.wqes[0].cqe_sequence;
    second_wqe.cq_producer_index =
        separate_cqs.wqes[0].cq_producer_index;
    second_wqe.cq_consume_sequence =
        separate_cqs.wqes[0].cq_consume_sequence;
    for (RnicCompletionCsvRow& row : separate_cqs.completion_rows) {
        if (row.wqe_id == std::optional<WqeId>(second_wqe.wqe_id)) {
            row.cq_id = second_wqe.cq_id;
            row.cq_post_sequence = second_wqe.cqe_sequence;
            row.cq_consume_sequence = second_wqe.cq_consume_sequence;
        }
    }
    try {
        simllm::rnic::validateRnicSessionResultRecord(separate_cqs);
        test.check(true, "CQE sequences are scoped by CQ identity");
    } catch (const std::exception& error) {
        test.check(
            false,
            std::string("CQ-scoped sequence was rejected: ")
                + error.what());
    }
    RnicSessionResultRecord duplicate_cq_sequence = separate_cqs;
    duplicate_cq_sequence.wqes[1].cq_id =
        duplicate_cq_sequence.wqes[0].cq_id;
    for (RnicCompletionCsvRow& row :
         duplicate_cq_sequence.completion_rows) {
        if (row.wqe_id
            == std::optional<WqeId>(
                duplicate_cq_sequence.wqes[1].wqe_id)) {
            row.cq_id = duplicate_cq_sequence.wqes[1].cq_id;
        }
    }
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionResultRecord(
                duplicate_cq_sequence);
        },
        "duplicate CQE sequence is rejected within one CQ");
    RnicSessionResultRecord zero_cqe = bypass.result;
    zero_cqe.wqes[0].cqe_sequence = 0;
    zero_cqe.wqes[0].cq_consume_sequence = 0;
    zero_cqe.completion_rows[0].cq_post_sequence = 0;
    zero_cqe.completion_rows[0].cq_consume_sequence = 0;
    test.expectThrowAs<std::invalid_argument>(
        [&]() {
            simllm::rnic::validateRnicSessionResultRecord(zero_cqe);
        },
        "CQE sequences are one based");
}

void testUnsignaledErrorProjection(TestRunner& test) {
    RnicDeviceConfig config = scalarConfig(2, 0);
    config.qpc.enabled = false;
    config.work_queue.qpc_lookup_service_ps = 0;
    config.work_queue.wqe_fetch_service_ps = 0;
    config.work_queue.scheduler_service_ps = 0;
    config.work_queue.cqe_write_service_ps = 0;
    config.network.enabled = true;
    FakeNetworkPort network(1, 0);
    network.rejectNext();
    RnicDeviceAttachments attachments;
    attachments.network_port = &network;
    RnicDevice device(config, attachments);
    RnicAuthorityAudit audit(
        RnicHardwareMode::Structural, {true, false});
    WorkRequest request;
    request.wr_id = 901;
    request.flow_id = 902;
    request.flow_tag = 9;
    request.destination = 4;
    request.payload_bytes = 128;
    request.signaled = false;
    const auto posted = device.postSend(request, 0);
    audit.noteNativePost();
    device.ringDoorbell(0);
    device.progress(0);
    std::vector<CompletionEntry> completions =
        device.pollCompletionQueue(1, 0);
    const RnicSessionConfigRecord session =
        makeStructuralSessionConfigRecord(
            "session-unsignaled-error", "rnic-cn", device);
    try {
        const RnicSessionResultRecord result =
            projectStructuralSessionResult(
                session, device, completions, audit);
        test.check(
            posted.status == PostStatus::Accepted
                && completions.size() == 1 && result.wqes.size() == 1
                && !result.wqes[0].signaled
                && result.wqes[0].completion_status
                    == std::optional<CompletionStatus>(
                        CompletionStatus::NetworkRejected)
                && result.wqes[0].cqe_sequence.has_value()
                && result.wqes[0].state
                    == simllm::rnic::WqeState::Completed,
            "unsignaled failure projects its mandatory error CQE");
    } catch (const std::exception& error) {
        test.check(
            false,
            std::string("unsignaled failure projection was rejected: ")
                + error.what());
    }
}

PcieFabricConfig secondDeviceFabricConfig(
    std::uint16_t lane_count,
    std::uint64_t host_endpoint_id) {
    PcieFabricConfig fabric = defaultPcieFabricConfig();
    fabric.lane_count = lane_count;
    fabric.host_endpoint_id = host_endpoint_id;
    PciePathConfig gpu_path;
    gpu_path.path_id = 3;
    gpu_path.endpoint = PcieEndpointKind::GpuMemory;
    fabric.paths.push_back(gpu_path);
    return fabric;
}

HostMemoryAllocation makeSecondDeviceAllocation(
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
    allocation.virtual_address = virtual_base + slot * 32 * page_size;
    allocation.length_bytes = length_bytes;
    allocation.pages.page_size_bytes = page_size;
    for (std::size_t page = 0; page < page_count; ++page) {
        allocation.pages.physical_page_addresses.push_back(
            physical_base + (slot * 32 + page) * page_size);
    }
    allocation.mkey = mkey;
    return allocation;
}

RnicDeviceConfig attributedSubmissionConfig(
    RnicProducerShape shape,
    std::uint16_t lane_count,
    std::uint64_t host_endpoint_id,
    std::uint64_t rnic_endpoint_id) {
    const bool gpu_initiated = shape == RnicProducerShape::GpuInitiated;
    const bool cpu_proxy = shape == RnicProducerShape::CpuProxy;
    const PcieEndpointKind ring_endpoint = gpu_initiated
        ? PcieEndpointKind::GpuMemory
        : PcieEndpointKind::HostPinnedMemory;
    const std::uint32_t ring_path = gpu_initiated ? 3 : 2;
    const PcieEndpointKind data_endpoint =
        (rnic_endpoint_id == 0 && shape != RnicProducerShape::HostCpuDriver)
        ? PcieEndpointKind::GpuMemory
        : PcieEndpointKind::HostPinnedMemory;
    const std::uint32_t data_path =
        data_endpoint == PcieEndpointKind::GpuMemory ? 3 : 2;

    RnicDeviceConfig config;
    config.identity.qpn = 19;
    config.identity.policy_context_token = 2900;
    config.work_queue.sq_id = 201;
    config.work_queue.cq_id = 203;
    config.work_queue.source = 7;
    config.work_queue.qpn = 19;
    config.work_queue.policy_context_token = 2900;
    config.work_queue.sq_depth = 16;
    config.work_queue.cq_depth = 16;
    config.dma.enabled = true;
    config.dma.fabric = secondDeviceFabricConfig(lane_count, host_endpoint_id);
    config.dma.fabric_endpoint_id = rnic_endpoint_id;
    config.dma.work_queue.pcie_doorbell_record_path_id = ring_path;
    config.dma.work_queue.pcie_sq_memory_path_id = ring_path;
    config.dma.work_queue.pcie_cq_memory_path_id = ring_path;
    config.host_memory.enabled = true;
    config.host_memory.device_owner_id = 920;
    config.host_memory.work_queue.qpc_icm_allocation_id = 21;
    config.host_memory.work_queue.sq_ring_allocation_id = 22;
    config.host_memory.work_queue.rq_ring_allocation_id = 23;
    config.host_memory.work_queue.cq_ring_allocation_id = 24;
    config.host_memory.work_queue.doorbell_record_allocation_id = 25;
    auto make_unattr_alloc = [](
        std::uint64_t alloc_id,
        HostMemoryObjectKind obj_kind,
        HostMemoryOwnerKind own_kind,
        std::uint64_t own_id,
        PcieEndpointKind ep,
        std::uint32_t pid,
        std::uint64_t slot,
        std::size_t pages,
        std::uint64_t bytes,
        std::optional<std::uint32_t> mkey = std::nullopt) {
        constexpr std::uint64_t vbase = UINT64_C(0x300000000);
        constexpr std::uint64_t pbase = UINT64_C(0x400000000);
        constexpr std::uint64_t page_size = 4096;
        HostMemoryAllocation alloc;
        alloc.allocation_id = alloc_id;
        alloc.device_owner_id = 920;
        alloc.object_kind = obj_kind;
        alloc.owner_kind = own_kind;
        alloc.owner_id = own_id;
        alloc.endpoint = ep;
        alloc.path_id = pid;
        alloc.virtual_address = vbase + slot * 4 * page_size;
        alloc.length_bytes = bytes;
        alloc.pages.page_size_bytes = page_size;
        for (std::size_t p = 0; p < pages; ++p) {
            alloc.pages.physical_page_addresses.push_back(
                pbase + (slot * 4 + p) * page_size);
        }
        alloc.mkey = mkey;
        return alloc;
    };
    config.host_memory.allocations = {
        make_unattr_alloc(
            21, HostMemoryObjectKind::QpcIcm, HostMemoryOwnerKind::QueuePair,
            19, PcieEndpointKind::HostPinnedMemory, 2, 1, 1, 256),
        make_unattr_alloc(
            22, HostMemoryObjectKind::SqRing, HostMemoryOwnerKind::SendQueue,
            201, ring_endpoint, ring_path, 2, 1, 16 * 64),
        make_unattr_alloc(
            23, HostMemoryObjectKind::RqRing,
            HostMemoryOwnerKind::ReceiveQueue, 202,
            PcieEndpointKind::HostPinnedMemory, 2, 3, 1, 16 * 64),
        make_unattr_alloc(
            24, HostMemoryObjectKind::CqRing,
            HostMemoryOwnerKind::CompletionQueue, 203, ring_endpoint,
            ring_path, 4, 1, 16 * 64),
        make_unattr_alloc(
            25, HostMemoryObjectKind::DoorbellRecord,
            HostMemoryOwnerKind::SendQueue, 201, ring_endpoint, ring_path, 5,
            1, 4),
        make_unattr_alloc(
            26, HostMemoryObjectKind::DataRegion,
            HostMemoryOwnerKind::MemoryRegion, 177, data_endpoint, data_path,
            6, 2, 8192, 177),
    };
    config.submission.producer_shape = shape;
    config.submission.producer_id =
        shape == RnicProducerShape::HostCpuDriver ? 7101
        : (shape == RnicProducerShape::CpuProxy ? 7102 : 7103);
    config.submission.cq_consumer_id =
        shape == RnicProducerShape::HostCpuDriver ? 8101
        : (shape == RnicProducerShape::CpuProxy ? 8102 : 8103);
    config.submission.rnic_requester_id = 9100;
    if (cpu_proxy) {
        config.submission.descriptor_writer_id = 7202;
        config.submission.descriptor_queue_allocation_id = 27;
        config.host_memory.allocations.push_back(make_unattr_alloc(
            27, HostMemoryObjectKind::DescriptorQueue,
            HostMemoryOwnerKind::SubmissionProducer, 7202,
            PcieEndpointKind::HostPinnedMemory, 2, 7, 1, 4096));
    }
    return config;
}

GpuDeviceConfig buildSecondDeviceGpuConfig(
    std::uint16_t lane_count,
    std::uint64_t host_endpoint_id,
    std::uint64_t gpu_id,
    std::uint32_t requester_id,
    std::uint64_t endpoint_id,
    std::uint64_t ordering_domain,
    bool memory_enabled,
    std::uint64_t owner_id,
    std::uint64_t allocation_id,
    std::uint32_t mkey,
    bool gpu_direct,
    std::vector<std::uint64_t> grants,
    std::uint64_t slot = 1) {
    GpuDeviceConfig gpu;
    gpu.identity.gpu_id = gpu_id;
    gpu.identity.requester_id = requester_id;
    gpu.fabric.enabled = true;
    gpu.fabric.fabric = secondDeviceFabricConfig(lane_count, host_endpoint_id);
    gpu.fabric.endpoint_id = endpoint_id;
    gpu.fabric.ordering_domain = ordering_domain;
    gpu.memory.enabled = memory_enabled;
    if (memory_enabled) {
        gpu.memory.device_owner_id = owner_id;
        gpu.memory.allocations = {
            makeSecondDeviceAllocation(
                allocation_id,
                owner_id,
                HostMemoryObjectKind::DataRegion,
                HostMemoryOwnerKind::MemoryRegion,
                mkey,
                gpu_direct ? PcieEndpointKind::GpuMemory
                           : PcieEndpointKind::HostPinnedMemory,
                gpu_direct ? 3U : 2U,
                UINT64_C(0x500000000),
                UINT64_C(0x600000000),
                slot,
                16,
                16 * 4096,
                mkey),
        };
        gpu.memory.peer_read_grants = std::move(grants);
    }
    return gpu;
}

void testSecondDeviceProjection(TestRunner& test) {
    auto render_composed = [](
        std::uint64_t host_ep,
        std::uint64_t nic_ep,
        std::uint64_t gpu_ep,
        bool gpu_direct,
        std::vector<std::uint64_t> gpu_grants,
        std::vector<std::uint64_t> nic_grants) {
        auto fabric = std::make_shared<PcieFabric>(
            secondDeviceFabricConfig(16, host_ep));
        auto registry = std::make_shared<VirtualHostMemory>(
            VirtualHostMemoryConfig{});
        GpuDeviceAttachments gpu_att;
        gpu_att.shared_pcie_fabric = fabric;
        gpu_att.shared_memory = registry;
        GpuDevice gpu(
            buildSecondDeviceGpuConfig(
                16, host_ep, 1, 9101, gpu_ep, 31, true, 930, 81, 277,
                gpu_direct, std::move(gpu_grants)),
            gpu_att);
        RnicDeviceConfig nic_cfg = attributedSubmissionConfig(
            RnicProducerShape::HostCpuDriver, 16, host_ep, nic_ep);
        nic_cfg.dma.shared_ordering_domain_namespace = 7;
        nic_cfg.dma.work_queue.pcie_submission_ordering_domain = 0;
        nic_cfg.dma.work_queue.pcie_completion_ordering_domain = 0;
        nic_cfg.host_memory.peer_read_grants = std::move(nic_grants);
        RnicDeviceAttachments nic_att;
        nic_att.shared_pcie_fabric = fabric;
        nic_att.shared_host_memory = registry;
        RnicDevice nic(nic_cfg, nic_att);
        const RnicSessionConfigRecord rec =
            makeStructuralSessionConfigRecord("back50-check", "rnic-nn", nic);
        validateRnicSessionConfigRecord(rec);
        return rec;
    };

    const auto base = render_composed(4000, 4001, 4002, true, {920}, {});
    const auto host_ep_changed =
        render_composed(4009, 4001, 4002, true, {920}, {});
    const auto nic_ep_changed =
        render_composed(4000, 4011, 4002, true, {920}, {});
    const auto gpu_ep_changed =
        render_composed(4000, 4001, 4012, true, {920}, {});
    const auto ungranted =
        render_composed(4000, 4001, 4002, true, {}, {});
    const auto multi_grant_a =
        render_composed(4000, 4001, 4002, true, {920, 940}, {930, 941});
    const auto multi_grant_b =
        render_composed(4000, 4001, 4002, true, {940, 920}, {941, 930});
    test.check(
        base.hardware_config_sha256 != host_ep_changed.hardware_config_sha256
            && base.hardware_config_sha256
                != nic_ep_changed.hardware_config_sha256
            && base.hardware_config_sha256
                != gpu_ep_changed.hardware_config_sha256,
        "endpoint identities participate in effective-hardware hash");
    test.check(
        base.hardware_config_sha256 != ungranted.hardware_config_sha256
            && base.hardware_config_sha256
                != multi_grant_a.hardware_config_sha256
            && multi_grant_a.hardware_config_sha256
                == multi_grant_b.hardware_config_sha256,
        "peer read grants participate in hash and canonicalize order");

    // Teardown detachment: destroying the attached GPU removes gpu_devices.
    auto fabric = std::make_shared<PcieFabric>(
        secondDeviceFabricConfig(16, 4000));
    RnicDeviceConfig nic_cfg = dmaConfig();
    nic_cfg.dma.fabric = secondDeviceFabricConfig(16, 4000);
    nic_cfg.dma.fabric_endpoint_id = 4001;
    nic_cfg.dma.shared_ordering_domain_namespace = 7;
    nic_cfg.dma.work_queue.pcie_submission_ordering_domain = 0;
    nic_cfg.dma.work_queue.pcie_completion_ordering_domain = 0;
    RnicDeviceAttachments nic_att;
    nic_att.shared_pcie_fabric = fabric;
    RnicDevice nic(nic_cfg, nic_att);
    const std::string before_gpu = effectiveHardwareConfigSha256(nic);
    std::string during_gpu;
    {
        GpuDeviceAttachments gpu_att;
        gpu_att.shared_pcie_fabric = fabric;
        GpuDevice gpu(
            buildSecondDeviceGpuConfig(
                16, 4000, 1, 9101, 4002, 31, false, 0, 0, 0, false, {}),
            gpu_att);
        during_gpu = effectiveHardwareConfigSha256(nic);
    }
    const std::string after_gpu = effectiveHardwareConfigSha256(nic);
    test.check(
        before_gpu != during_gpu && before_gpu == after_gpu,
        "shared-fabric GPU attachment and destruction move and restore hash");
}

#ifndef SIMLLM_RNIC_SESSION_RECORD_EMBEDDED
std::string boolObject(
    const std::vector<std::pair<std::string, bool>>& values) {
    std::ostringstream output;
    output << '{';
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0) {
            output << ',';
        }
        output << jsonString(values[index].first) << ':'
               << (values[index].second ? "true" : "false");
    }
    output << '}';
    return output.str();
}

std::string studyJson() {
    const CompletedFixture structural = structuralFixture();
    const CompletedFixture bypass = bypassFixture(structural);
    std::ostringstream output;
    output << '{';
    output << "\"schema\":\"simllm-rnic-session-record-study-v1\",";
    output << "\"hash_rows\":[";
    bool first = true;
    for (std::size_t sq_depth : {32U, 64U}) {
        for (Picoseconds doorbell : {0ULL, 1000ULL}) {
            for (const std::string policy : {
                     "rnic-nn", "rnic-cn", "dcqcn"}) {
                if (!first) {
                    output << ',';
                }
                first = false;
                RnicDeviceConfig config =
                    scalarConfig(sq_depth, doorbell);
                config.network.enabled = true;
                output << "{\"config\":"
                       << configJson(
                              config,
                              "hash-" + std::to_string(sq_depth) + "-"
                                  + std::to_string(doorbell) + "-" + policy,
                              policy)
                       << ",\"doorbell_service_ps\":" << doorbell
                       << ",\"policy\":" << jsonString(policy)
                       << ",\"sq_depth\":" << sq_depth << '}';
            }
        }
    }
    output << "],\"sensitivity_rows\":[";
    const auto cases = sensitivityCases();
    for (std::size_t index = 0; index < cases.size(); ++index) {
        const SensitivityCase& item = cases[index];
        RnicDeviceConfig baseline =
            item.group == "scalar" ? scalarConfig() : dmaConfig();
        if (item.prepare) {
            item.prepare(baseline);
        }
        RnicDeviceConfig changed = baseline;
        item.mutate(changed);
        if (index != 0) {
            output << ',';
        }
        output << "{\"after_hash\":"
               << jsonString(hashConfig(changed, item.changed_shared))
               << ",\"before_hash\":"
               << jsonString(hashConfig(baseline, item.baseline_shared))
               << ",\"field\":" << jsonString(item.field)
               << ",\"group\":" << jsonString(item.group) << '}';
    }
    output << "],\"inactive_hash_guards\":";
    const std::string baseline = hashConfig(scalarConfig());
    RnicDeviceConfig identities = scalarConfig();
    identities.identity.qpn = 19;
    identities.work_queue.qpn = 19;
    identities.identity.policy_context_token = 9003;
    identities.work_queue.policy_context_token = 9003;
    identities.work_queue.sq_id = 51;
    identities.work_queue.cq_id = 53;
    identities.work_queue.source = 7;
    RnicDeviceConfig inert = scalarConfig();
    inert.dma.fabric.lane_count = 0;
    inert.dma.fabric.paths.clear();
    RnicDevice hash_identity_device(scalarConfig());
    const auto session_a = makeStructuralSessionConfigRecord(
        "hash-session-a", "rnic-nn", hash_identity_device);
    const auto session_b = makeStructuralSessionConfigRecord(
        "hash-session-b", "rnic-nn", hash_identity_device);
    const auto policy_b = makeStructuralSessionConfigRecord(
        "hash-session-a", "dcqcn", hash_identity_device);
    RnicDeviceConfig reordered = dmaConfig();
    std::swap(reordered.dma.fabric.paths[2], reordered.dma.fabric.paths[3]);
    RnicDeviceConfig disabled_path = dmaConfig();
    disabled_path.dma.fabric.paths[3].enabled = false;
    const std::string disabled_path_hash = hashConfig(disabled_path);
    disabled_path.dma.fabric.paths[3].endpoint =
        PcieEndpointKind::DeviceMemory;
    disabled_path.dma.fabric.paths[3].base_latency_ps = 99;
    configureFixed(
        disabled_path.dma.fabric.paths[3].analytical_penalties.numa);
    RnicDeviceConfig inert_nonposted_data = dmaConfig();
    ++inert_nonposted_data.dma.fabric.host_to_device_credits
         .nonposted_data_credits;
    ++inert_nonposted_data.dma.fabric.device_to_host_credits
         .nonposted_data_credits;
    output << boolObject({
        {"policy_permutation", session_a.hardware_config_sha256
            == policy_b.hardware_config_sha256},
        {"session_id", session_a.hardware_config_sha256
            == session_b.hardware_config_sha256},
        {"correlation_identity", hashConfig(identities) == baseline},
        {"disabled_dma_payload", hashConfig(inert) == baseline},
        {"path_declaration_order", hashConfig(reordered)
            == hashConfig(dmaConfig())},
        {"disabled_path_payload", hashConfig(disabled_path)
            == disabled_path_hash},
        {"unused_nonposted_data_credits",
         hashConfig(inert_nonposted_data) == hashConfig(dmaConfig())},
    });
    output << ",\"dma_config\":"
           << configJson(dmaConfig(), "session-dma-reader", "rnic-nn");
    output << ",\"structural_config\":" << structural.config_json;
    output << ",\"structural_result\":" << structural.result_json;
    output << ",\"structural_bookkeeping\":"
           << structural.bookkeeping_json;
    output << ",\"structural_completion_csv\":"
           << jsonString(structural.completion_csv);
    output << ",\"bypass_config\":" << bypass.config_json;
    output << ",\"bypass_result\":" << bypass.result_json;
    output << ",\"bypass_bookkeeping\":" << bypass.bookkeeping_json;
    output << ",\"projection_checks\":";
    output << boolObject({
        {"one_to_one", structural.result.wqes.size() == 2
            && structural.result.completion_rows.size() == 2},
        {"stable_keys", structural.result.wqes[0].key.post_sequence == 1
            && structural.result.wqes[1].key.post_sequence == 2},
        {"no_structural_rq", std::none_of(
            structural.result.completion_rows.begin(),
            structural.result.completion_rows.end(),
            [](const auto& row) { return row.rq_id.has_value(); })},
        {"native_timestamps", std::all_of(
            structural.result.wqes.begin(),
            structural.result.wqes.end(),
            [](const auto& wqe) {
                return wqe.timeline.network_outcome_at_ps.has_value()
                    && wqe.timeline.cqe_visible_at_ps.has_value()
                    && wqe.timeline.polled_at_ps.has_value();
            })},
    });
    output << ",\"authority_negative_controls\":";
    bool both_rejected = false;
    bool neither_rejected = false;
    bool wrong_native_rejected = false;
    bool wrong_legacy_rejected = false;
    try {
        RnicAuthorityAudit invalid(
            RnicHardwareMode::Structural, {true, true});
        (void)invalid;
    } catch (const std::invalid_argument&) {
        both_rejected = true;
    }
    try {
        RnicAuthorityAudit invalid(
            RnicHardwareMode::Bypass, {false, false});
        (void)invalid;
    } catch (const std::invalid_argument&) {
        neither_rejected = true;
    }
    RnicAuthorityAudit structural_audit(
        RnicHardwareMode::Structural, {true, false});
    try {
        structural_audit.noteLegacyMutation();
    } catch (const std::logic_error&) {
        wrong_legacy_rejected = true;
    }
    RnicAuthorityAudit bypass_audit(
        RnicHardwareMode::Bypass, {false, true});
    try {
        bypass_audit.noteNativePost();
    } catch (const std::logic_error&) {
        wrong_native_rejected = true;
    }
    output << boolObject({
        {"both_rejected", both_rejected},
        {"neither_rejected", neither_rejected},
        {"wrong_native_rejected", wrong_native_rejected},
        {"wrong_legacy_rejected", wrong_legacy_rejected},
        {"failed_counters_unchanged",
         structural_audit.counters().legacy_mutations == 0
             && bypass_audit.counters().native_posts == 0},
    });
    output << '}';
    return output.str();
}

std::string secondDeviceStudyJson() {
    auto emit_record = [](const RnicDevice& device, const char* session_id) {
        const RnicSessionConfigRecord rec =
            makeStructuralSessionConfigRecord(session_id, "rnic-nn", device);
        validateRnicSessionConfigRecord(rec);
        return renderRnicSessionConfigJson(rec);
    };

    // Unattributed baselines (v1, bypass, v2, v3_host, v3_proxy, v3_gpu).
    RnicDeviceConfig v1_cfg;
    v1_cfg.work_queue.sq_depth = 64;
    v1_cfg.work_queue.cq_depth = 64;
    v1_cfg.work_queue.doorbell_service_ps = 37;
    v1_cfg.work_queue.wqe_fetch_service_ps = 11;
    v1_cfg.work_queue.qpc_lookup_service_ps = 5;
    v1_cfg.work_queue.scheduler_service_ps = 7;
    v1_cfg.work_queue.cqe_write_service_ps = 13;
    v1_cfg.network.enabled = true;
    FakeNetworkPort v1_net(1, 0);
    RnicDeviceAttachments v1_att;
    v1_att.network_port = &v1_net;
    RnicDevice v1_dev(v1_cfg, v1_att);
    const RnicSessionConfigRecord v1_structural_rec =
        makeStructuralSessionConfigRecord("session-native", "rnic-nn", v1_dev);
    validateRnicSessionConfigRecord(v1_structural_rec);
    const RnicSessionConfigRecord v1_bypass_rec =
        makeBypassSessionConfigRecord("session-bypass", "rnic-nn-fluid");
    validateRnicSessionConfigRecord(v1_bypass_rec);
    RnicDevice unattr_host(attributedSubmissionConfig(
        RnicProducerShape::HostCpuDriver, 16, 0, 0));
    RnicDevice unattr_proxy(attributedSubmissionConfig(
        RnicProducerShape::CpuProxy, 16, 0, 0));
    RnicDevice unattr_gpu(attributedSubmissionConfig(
        RnicProducerShape::GpuInitiated, 16, 0, 0));
    RnicSessionConfigRecord v2_compat = makeStructuralSessionConfigRecord(
        "submission-v2", "rnic-nn", unattr_host);
    {
        const std::string v3_s = "simllm-rnic-effective-hardware-v3";
        const std::string v2_s = "simllm-rnic-effective-hardware-v2";
        const std::size_t sp = v2_compat.effective_hardware_json->find(v3_s);
        const std::string sub_f = ",\"submission\":{";
        const std::size_t subp = v2_compat.effective_hardware_json->find(sub_f);
        const std::size_t sube =
            v2_compat.effective_hardware_json->find('}', subp + sub_f.size());
        v2_compat.effective_hardware_json->replace(sp, v3_s.size(), v2_s);
        v2_compat.effective_hardware_json->erase(subp, sube - subp + 1U);
        v2_compat.hardware_config_sha256 =
            rnicSha256Hex(*v2_compat.effective_hardware_json);
        validateRnicSessionConfigRecord(v2_compat);
    }

    // Valid fixture 1: v1 attributed RNIC only (owned fabric).
    RnicDeviceConfig f1_cfg = dmaConfig();
    f1_cfg.dma.fabric = secondDeviceFabricConfig(16, 4000);
    f1_cfg.dma.fabric_endpoint_id = 4001;
    RnicDevice f1_dev(f1_cfg);
    const std::string f1_json = emit_record(f1_dev, "f1-v1-attributed-rnic");

    // Valid fixture 2 & lifecycle: v1 shared fabric + memory-disabled GPU.
    std::string f2_before_gpu_sha;
    std::string f2_json;
    std::string f2_during_gpu_sha;
    std::string f2_after_gpu_sha;
    {
        auto fab = std::make_shared<PcieFabric>(
            secondDeviceFabricConfig(16, 4000));
        RnicDeviceConfig cfg = dmaConfig();
        cfg.dma.fabric = secondDeviceFabricConfig(16, 4000);
        cfg.dma.fabric_endpoint_id = 4001;
        cfg.dma.shared_ordering_domain_namespace = 7;
        cfg.dma.work_queue.pcie_submission_ordering_domain = 0;
        cfg.dma.work_queue.pcie_completion_ordering_domain = 0;
        RnicDeviceAttachments att;
        att.shared_pcie_fabric = fab;
        RnicDevice nic(cfg, att);
        f2_before_gpu_sha = effectiveHardwareConfigSha256(nic);
        {
            GpuDeviceAttachments gatt;
            gatt.shared_pcie_fabric = fab;
            GpuDevice gpu(
                buildSecondDeviceGpuConfig(
                    16, 4000, 1, 9101, 4002, 31, false, 0, 0, 0, false, {}),
                gatt);
            f2_during_gpu_sha = effectiveHardwareConfigSha256(nic);
            f2_json = emit_record(nic, "f2-v1-shared-gpu-nomem");
        }
        f2_after_gpu_sha = effectiveHardwareConfigSha256(nic);
    }

    // Valid fixture 3: v1 shared fabric + GPU with owned memory registry.
    std::string f3_json;
    {
        auto fab = std::make_shared<PcieFabric>(
            secondDeviceFabricConfig(16, 4000));
        GpuDeviceAttachments gatt;
        gatt.shared_pcie_fabric = fab;
        GpuDevice gpu(
            buildSecondDeviceGpuConfig(
                16, 4000, 1, 9101, 4002, 31, true, 930, 81, 277, true, {920}),
            gatt);
        RnicDeviceConfig cfg = dmaConfig();
        cfg.dma.fabric = secondDeviceFabricConfig(16, 4000);
        cfg.dma.fabric_endpoint_id = 4001;
        cfg.dma.shared_ordering_domain_namespace = 7;
        cfg.dma.work_queue.pcie_submission_ordering_domain = 0;
        cfg.dma.work_queue.pcie_completion_ordering_domain = 0;
        RnicDeviceAttachments att;
        att.shared_pcie_fabric = fab;
        RnicDevice nic(cfg, att);
        f3_json = emit_record(nic, "f3-v1-shared-gpu-owned-mem");
    }

    // Valid fixtures 4..7: BACK-46 host_bounce and gpu_direct (ungranted vs granted).
    auto build_back46 = [&](bool gpu_direct,
                            std::vector<std::uint64_t> gpu_grants,
                            std::vector<std::uint64_t> nic_grants,
                            std::uint64_t host_ep,
                            std::uint64_t nic_ep,
                            std::uint64_t gpu_ep,
                            std::uint64_t gpu_id,
                            std::uint32_t gpu_req,
                            std::uint64_t gpu_dom,
                            std::uint64_t gpu_owner,
                            std::uint32_t gpu_mkey,
                            bool share_registry,
                            const char* sid) {
        auto fab = std::make_shared<PcieFabric>(
            secondDeviceFabricConfig(16, host_ep));
        auto reg = std::make_shared<VirtualHostMemory>(
            VirtualHostMemoryConfig{});
        GpuDeviceAttachments gatt;
        gatt.shared_pcie_fabric = fab;
        if (share_registry) {
            gatt.shared_memory = reg;
        }
        GpuDevice gpu(
            buildSecondDeviceGpuConfig(
                16, host_ep, gpu_id, gpu_req, gpu_ep, gpu_dom, true,
                gpu_owner, 81, gpu_mkey, gpu_direct, std::move(gpu_grants)),
            gatt);
        RnicDeviceConfig cfg = attributedSubmissionConfig(
            RnicProducerShape::HostCpuDriver, 16, host_ep, nic_ep);
        cfg.dma.shared_ordering_domain_namespace = 7;
        cfg.dma.work_queue.pcie_submission_ordering_domain = 0;
        cfg.dma.work_queue.pcie_completion_ordering_domain = 0;
        cfg.host_memory.peer_read_grants = std::move(nic_grants);
        RnicDeviceAttachments att;
        att.shared_pcie_fabric = fab;
        att.shared_host_memory = reg;
        RnicDevice nic(cfg, att);
        return emit_record(nic, sid);
    };

    const std::string f4_json = build_back46(
        false, {}, {}, 4000, 4001, 4002, 1, 9101, 31, 930, 277, true,
        "f4-back46-host-bounce-ungranted");
    const std::string f5_json = build_back46(
        false, {920}, {}, 4000, 4001, 4002, 1, 9101, 31, 930, 277, true,
        "f5-back46-host-bounce-granted");
    const std::string f6_json = build_back46(
        true, {}, {}, 4000, 4001, 4002, 1, 9101, 31, 930, 277, true,
        "f6-back46-gpu-direct-ungranted");
    const std::string f7_json = build_back46(
        true, {920}, {}, 4000, 4001, 4002, 1, 9101, 31, 930, 277, true,
        "f7-back46-gpu-direct-granted");

    // Valid fixture 8: v3 cpu_proxy with RNIC peer_read_grants and two GPUs,
    // built in both (4002, 4003) and (4003, 4002) attachment orders.
    auto build_two_gpus = [&](bool reverse_order, const char* sid) {
        auto fab = std::make_shared<PcieFabric>(
            secondDeviceFabricConfig(16, 4000));
        auto reg = std::make_shared<VirtualHostMemory>(
            VirtualHostMemoryConfig{});
        GpuDeviceAttachments gatt;
        gatt.shared_pcie_fabric = fab;
        gatt.shared_memory = reg;
        const GpuDeviceConfig g_low = buildSecondDeviceGpuConfig(
            16, 4000, 1, 9101, 4002, 31, true, 930, 81, 277, true, {920, 931},
            1);
        const GpuDeviceConfig g_high = buildSecondDeviceGpuConfig(
            16, 4000, 2, 9102, 4003, 32, true, 931, 82, 278, false, {920}, 2);
        std::unique_ptr<GpuDevice> first;
        std::unique_ptr<GpuDevice> second;
        if (!reverse_order) {
            first = std::make_unique<GpuDevice>(g_low, gatt);
            second = std::make_unique<GpuDevice>(g_high, gatt);
        } else {
            first = std::make_unique<GpuDevice>(g_high, gatt);
            second = std::make_unique<GpuDevice>(g_low, gatt);
        }
        RnicDeviceConfig cfg = attributedSubmissionConfig(
            RnicProducerShape::CpuProxy, 16, 4000, 4001);
        cfg.dma.shared_ordering_domain_namespace = 7;
        cfg.dma.work_queue.pcie_submission_ordering_domain = 0;
        cfg.dma.work_queue.pcie_completion_ordering_domain = 0;
        cfg.host_memory.peer_read_grants = reverse_order
            ? std::vector<std::uint64_t>{931, 930}
            : std::vector<std::uint64_t>{930, 931};
        RnicDeviceAttachments att;
        att.shared_pcie_fabric = fab;
        att.shared_host_memory = reg;
        RnicDevice nic(cfg, att);
        return emit_record(nic, sid);
    };
    const std::string f8_json =
        build_two_gpus(false, "f8-v3-proxy-two-gpus-forward");
    const std::string f8_reverse_json =
        build_two_gpus(true, "f8-v3-proxy-two-gpus-reverse");

    // Sensitivity variants against f7 (BACK-46 gpu_direct granted).
    const std::string s_host_ep = build_back46(
        true, {920}, {}, 4009, 4001, 4002, 1, 9101, 31, 930, 277, true, "s-host-ep");
    const std::string s_nic_ep = build_back46(
        true, {920}, {}, 4000, 4011, 4002, 1, 9101, 31, 930, 277, true, "s-nic-ep");
    const std::string s_nic_unattr = build_back46(
        true, {920}, {}, 4000, 0, 4002, 1, 9101, 31, 930, 277, true, "s-nic-unattr");
    const std::string s_gpu_ep = build_back46(
        true, {920}, {}, 4000, 4001, 4012, 1, 9101, 31, 930, 277, true, "s-gpu-ep");
    const std::string s_gpu_id = build_back46(
        true, {920}, {}, 4000, 4001, 4002, 2, 9101, 31, 930, 277, true, "s-gpu-id");
    const std::string s_gpu_req = build_back46(
        true, {920}, {}, 4000, 4001, 4002, 1, 9199, 31, 930, 277, true, "s-gpu-req");
    const std::string s_gpu_dom = build_back46(
        true, {920}, {}, 4000, 4001, 4002, 1, 9101, 39, 930, 277, true, "s-gpu-dom");
    const std::string s_gpu_owner = build_back46(
        true, {920}, {}, 4000, 4001, 4002, 1, 9101, 31, 939, 277, true, "s-gpu-owner");
    const std::string s_gpu_mkey = build_back46(
        true, {920}, {}, 4000, 4001, 4002, 1, 9101, 31, 930, 299, true, "s-gpu-mkey");
    const std::string s_gpu_owned_scope = build_back46(
        true, {920}, {}, 4000, 4001, 4002, 1, 9101, 31, 930, 277, false, "s-gpu-owned-scope");
    const std::string s_gpu_grant_extra = build_back46(
        true, {920, 940}, {}, 4000, 4001, 4002, 1, 9101, 31, 930, 277, true, "s-gpu-grant-extra");
    const std::string s_gpu_grant_perm = build_back46(
        true, {940, 920}, {}, 4000, 4001, 4002, 1, 9101, 31, 930, 277, true, "s-gpu-grant-perm");
    const std::string s_nic_grant = build_back46(
        true, {920}, {930}, 4000, 4001, 4002, 1, 9101, 31, 930, 277, true, "s-nic-grant");
    const std::string s_nic_grant_extra = build_back46(
        true, {920}, {930, 941}, 4000, 4001, 4002, 1, 9101, 31, 930, 277, true, "s-nic-grant-extra");
    const std::string s_nic_grant_perm = build_back46(
        true, {920}, {941, 930}, 4000, 4001, 4002, 1, 9101, 31, 930, 277, true, "s-nic-grant-perm");

    std::ostringstream out;
    out << '{';
    out << "\"unattributed\":{";
    out << "\"v1_structural\":" << renderRnicSessionConfigJson(v1_structural_rec) << ',';
    out << "\"bypass\":" << renderRnicSessionConfigJson(v1_bypass_rec) << ',';
    out << "\"v2\":" << renderRnicSessionConfigJson(v2_compat) << ',';
    out << "\"v3_host\":" << emit_record(unattr_host, "submission-v3-host") << ',';
    out << "\"v3_proxy\":" << emit_record(unattr_proxy, "submission-v3-proxy") << ',';
    out << "\"v3_gpu\":" << emit_record(unattr_gpu, "submission-v3-gpu");
    out << "},";
    out << "\"valid_fixtures\":{";
    out << "\"v1_attributed_rnic_only\":" << f1_json << ',';
    out << "\"v1_attributed_shared_gpu_nomem\":" << f2_json << ',';
    out << "\"v1_attributed_shared_gpu_owned_mem\":" << f3_json << ',';
    out << "\"v3_host_bounce_ungranted\":" << f4_json << ',';
    out << "\"v3_host_bounce_granted\":" << f5_json << ',';
    out << "\"v3_gpu_direct_ungranted\":" << f6_json << ',';
    out << "\"v3_gpu_direct_granted\":" << f7_json << ',';
    out << "\"v3_bidirectional_grants_two_gpus\":" << f8_json;
    out << "},";
    out << "\"two_gpus_reverse_attach\":" << f8_reverse_json << ',';
    out << "\"lifecycle\":{";
    out << "\"before_gpu_sha256\":" << jsonString(f2_before_gpu_sha) << ',';
    out << "\"during_gpu_sha256\":" << jsonString(f2_during_gpu_sha) << ',';
    out << "\"after_gpu_sha256\":" << jsonString(f2_after_gpu_sha);
    out << "},";
    out << "\"sensitivity\":{";
    out << "\"host_endpoint_id\":" << s_host_ep << ',';
    out << "\"rnic_fabric_endpoint_id\":" << s_nic_ep << ',';
    out << "\"rnic_fabric_endpoint_omitted\":" << s_nic_unattr << ',';
    out << "\"gpu_endpoint_id\":" << s_gpu_ep << ',';
    out << "\"gpu_id\":" << s_gpu_id << ',';
    out << "\"gpu_requester_id\":" << s_gpu_req << ',';
    out << "\"gpu_ordering_domain\":" << s_gpu_dom << ',';
    out << "\"gpu_device_owner_id\":" << s_gpu_owner << ',';
    out << "\"gpu_mkey\":" << s_gpu_mkey << ',';
    out << "\"gpu_memory_scope_owned\":" << s_gpu_owned_scope << ',';
    out << "\"gpu_grant_extra\":" << s_gpu_grant_extra << ',';
    out << "\"gpu_grant_permuted\":" << s_gpu_grant_perm << ',';
    out << "\"rnic_grant_added\":" << s_nic_grant << ',';
    out << "\"rnic_grant_extra\":" << s_nic_grant_extra << ',';
    out << "\"rnic_grant_permuted\":" << s_nic_grant_perm;
    out << "}}";
    return out.str();
}
#endif

}  // namespace

int runRnicSessionRecordChecks() {
    TestRunner test;
    testSha256(test);
    testHashContract(test);
    testAuthorityExclusivity(test);
    testProjection(test);
    testUnsignaledErrorProjection(test);
    testSecondDeviceProjection(test);
    {
        auto build_route_sha = [](simllm::rnic::GpuPeerFabricRoute route) {
            auto fab = std::make_shared<PcieFabric>(
                secondDeviceFabricConfig(16, 4000));
            GpuDeviceAttachments gatt;
            gatt.shared_pcie_fabric = fab;
            GpuDeviceConfig gcfg = buildSecondDeviceGpuConfig(
                16, 4000, 1, 9101, 4002, 31, true, 930, 81, 277, true, {920});
            gcfg.fabric.peer_route = route;
            GpuDevice gpu(gcfg, gatt);
            RnicDeviceConfig cfg = dmaConfig();
            cfg.dma.fabric = secondDeviceFabricConfig(16, 4000);
            cfg.dma.fabric_endpoint_id = 4001;
            cfg.dma.shared_ordering_domain_namespace = 7;
            cfg.dma.work_queue.pcie_submission_ordering_domain = 0;
            cfg.dma.work_queue.pcie_completion_ordering_domain = 0;
            RnicDeviceAttachments att;
            att.shared_pcie_fabric = fab;
            RnicDevice nic(cfg, att);
            const auto rec = makeStructuralSessionConfigRecord(
                "route-check", "rnic-nn", nic);
            return std::make_pair(
                *rec.effective_hardware_json, *rec.hardware_config_sha256);
        };
        const auto disabled = build_route_sha(
            simllm::rnic::GpuPeerFabricRoute::Disabled);
        const auto p2p = build_route_sha(
            simllm::rnic::GpuPeerFabricRoute::PcieSwitchP2p);
        const auto scale_up = build_route_sha(
            simllm::rnic::GpuPeerFabricRoute::DedicatedScaleUpPort);
        test.check(
            disabled.first.find("peer_route") == std::string::npos
                && p2p.first.find("\"peer_route\":\"pcie_switch_p2p\"")
                    != std::string::npos
                && scale_up.first.find(
                    "\"peer_route\":\"dedicated_scale_up_port\"")
                    != std::string::npos
                && disabled.second != p2p.second
                && disabled.second != scale_up.second
                && p2p.second != scale_up.second,
            "effective-hardware JSON omits Disabled peer_route and separates "
            "active route hashes");
    }
    {
        simllm::rnic::testing::FakeV2NetworkConfig port_cfg;
        port_cfg.link_bps = UINT64_C(200000000000);
        auto make_rx_record = [&port_cfg](
                                  bool rx_enabled,
                                  simllm::rnic::RnicRxServiceMode mode,
                                  std::uint64_t beat_bytes,
                                  simllm::rnic::Picoseconds period_ps,
                                  simllm::rnic::Picoseconds phase_ps,
                                  std::uint64_t token_cap,
                                  std::uint64_t drain_bps,
                                  std::uint64_t ingress_bytes) {
            simllm::rnic::testing::FakeV2NetworkPort port(port_cfg);
            RnicDeviceConfig cfg;
            cfg.network.enabled = true;
            cfg.network.abi_version = simllm::rnic::kNetworkPortAbiVersionV2;
            cfg.network.packetization.enabled = true;
            cfg.network.receive.enabled = rx_enabled;
            cfg.network.receive.ingress_bytes = ingress_bytes;
            cfg.network.receive.drain_bps = drain_bps;
            cfg.network.receive.service.mode = mode;
            if (mode == simllm::rnic::RnicRxServiceMode::SerializedPacketBeats) {
                cfg.network.receive.service.beat_bytes = beat_bytes;
                cfg.network.receive.service.period_ps = period_ps;
                cfg.network.receive.service.phase_ps = phase_ps;
                cfg.network.receive.service.token_capacity_bytes = token_cap;
            }
            RnicDeviceAttachments att;
            att.network_port = &port;
            RnicDevice nic(cfg, att);
            return makeStructuralSessionConfigRecord(
                "rx-service-check", "rnic-nn", nic);
        };
        const auto no_rx = make_rx_record(
            false,
            simllm::rnic::RnicRxServiceMode::Fluid,
            0,
            0,
            0,
            0,
            0,
            0);
        const auto fluid_rx = make_rx_record(
            true,
            simllm::rnic::RnicRxServiceMode::Fluid,
            0,
            0,
            0,
            0,
            UINT64_C(160000000000),
            262016);
        const auto ser_base = make_rx_record(
            true,
            simllm::rnic::RnicRxServiceMode::SerializedPacketBeats,
            64,
            5000,
            2500,
            4224,
            UINT64_C(160000000000),
            262016);
        const auto ser_w128 = make_rx_record(
            true,
            simllm::rnic::RnicRxServiceMode::SerializedPacketBeats,
            128,
            5000,
            2500,
            4224,
            UINT64_C(160000000000),
            262016);
        test.check(
            no_rx.effective_hardware_json == fluid_rx.effective_hardware_json
                && no_rx.hardware_config_sha256
                    == fluid_rx.hardware_config_sha256
                && fluid_rx.effective_hardware_json->find("receive_service")
                    == std::string::npos
                && ser_base.effective_hardware_json->find(
                    "\"receive_service\":{")
                    != std::string::npos
                && ser_base.hardware_config_sha256
                    != fluid_rx.hardware_config_sha256
                && ser_base.hardware_config_sha256
                    != ser_w128.hardware_config_sha256,
            "declared receive_service omits Fluid and separates active "
            "geometry hashes");

        auto expect_rejected_rx_json = [&test, &ser_base](
                                           std::string_view needle,
                                           std::string_view replacement,
                                           const char* label) {
            std::string mutated = *ser_base.effective_hardware_json;
            const std::size_t pos = mutated.find(needle);
            if (pos == std::string::npos) {
                test.check(false, label);
                return;
            }
            mutated.replace(pos, needle.size(), replacement);
            RnicSessionConfigRecord bad = ser_base;
            bad.effective_hardware_json = mutated;
            bad.hardware_config_sha256 = simllm::rnic::rnicSha256Hex(mutated);
            bool rejected = false;
            try {
                simllm::rnic::validateRnicSessionConfigRecord(bad);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            test.check(rejected, label);
        };
        expect_rejected_rx_json(
            "\"ready_semantics\":\"continuously_ready\"",
            "\"ready_semantics\":\"backpressured\"",
            "unsupported receive_service ready_semantics rejected");
        expect_rejected_rx_json(
            "\"mode\":\"serialized_packet_beats\"",
            "\"mode\":\"fluid\"",
            "fluid receive_service mode inside network.receive_service "
            "rejected");
        expect_rejected_rx_json(
            "\"phase_ps\":2500",
            "\"phase_ps\":5000",
            "phase_ps equal to period_ps rejected");
        expect_rejected_rx_json(
            "\"token_capacity_bytes\":4224",
            "\"token_capacity_bytes\":32",
            "token_capacity_bytes below beat_bytes rejected");
    }
    return test.failures();
}

#ifndef SIMLLM_RNIC_SESSION_RECORD_EMBEDDED
int main(int argc, char** argv) {
    if (argc == 4
        && std::string(argv[1]) == "--validate-effective-hardware") {
        try {
            std::ifstream input(argv[2], std::ios::binary);
            if (!input) {
                std::cerr << "cannot open effective-hardware input\n";
                return 2;
            }
            std::ostringstream bytes;
            bytes << input.rdbuf();
            if (!input.good() && !input.eof()) {
                std::cerr << "cannot read effective-hardware input\n";
                return 2;
            }
            RnicSessionConfigRecord record;
            record.session_id = "effective-hardware-probe";
            record.hardware_mode = RnicHardwareMode::Structural;
            record.authority =
                simllm::rnic::RnicWqeAuthority::SimllmNativeRnicSession;
            record.transport_policy = "rnic-nn";
            record.effective_hardware_json = bytes.str();
            record.hardware_config_sha256 = argv[3];
            simllm::rnic::validateRnicSessionConfigRecord(record);
            std::cout << "accepted\n";
            return 0;
        } catch (const std::invalid_argument& error) {
            std::cerr << "rejected: " << error.what() << '\n';
            return 1;
        } catch (const std::exception& error) {
            std::cerr << "effective-hardware probe failed: "
                      << error.what() << '\n';
            return 2;
        }
    }
    if (argc == 2 && std::string(argv[1]) == "--study-json") {
        try {
            std::cout << studyJson() << '\n';
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "session record study failed: "
                      << error.what() << '\n';
            return 1;
        }
    }
    if (argc == 2 && std::string(argv[1]) == "--second-device-study-json") {
        try {
            std::cout << secondDeviceStudyJson() << '\n';
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "second-device session record study failed: "
                      << error.what() << '\n';
            return 1;
        }
    }
    if (argc != 1) {
        std::cerr << "usage: " << argv[0]
                  << " [--study-json | --validate-effective-hardware FILE SHA256]\n";
        return 2;
    }
    const int failures = runRnicSessionRecordChecks();
    if (failures != 0) {
        std::cerr << failures
                  << " RNIC session-record checks failed\n";
        return 1;
    }
    std::cout << "RNIC session-record checks passed\n";
    return 0;
}
#endif
