#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fake_network.h"

#include "simllm/rnic/rnic_anomaly_table.h"
#include "simllm/rnic/rnic_cmodel_c.h"
#include "simllm/rnic/rnic_device.h"
#include "simllm/rnic/rnic_hw_profile.h"
#include "simllm/rnic/rnic_rx_pipeline.h"
#include "simllm/rnic/rnic_tx_pipeline.h"
#include "simllm/rnic/session_record.h"

namespace {

using simllm::rnic::AnomalyKind;
using simllm::rnic::CompletionEntry;
using simllm::rnic::EvidenceClass;
using simllm::rnic::kConnectX5_100G;
using simllm::rnic::kConnectX7_400G;
using simllm::rnic::kNetworkPortAbiVersionV1;
using simllm::rnic::kRnicAnomalyTable;
using simllm::rnic::kRnicAnomalyRowCount;
using simllm::rnic::kRnicHwProfileSchema;
using simllm::rnic::NetworkEvent;
using simllm::rnic::NetworkEventKind;
using simllm::rnic::NetworkPort;
using simllm::rnic::NetworkPortCapabilities;
using simllm::rnic::NetworkSubmitResult;
using simllm::rnic::NetworkToken;
using simllm::rnic::NetworkTxDescriptor;
using simllm::rnic::Picoseconds;
using simllm::rnic::PostStatus;
using simllm::rnic::RnicAnomalyRow;
using simllm::rnic::RnicDevice;
using simllm::rnic::RnicDeviceAttachments;
using simllm::rnic::RnicDeviceConfig;
using simllm::rnic::RnicHwProfile;
using simllm::rnic::RnicRxOutcome;
using simllm::rnic::RnicRxPacket;
using simllm::rnic::RnicRxPipeline;
using simllm::rnic::RnicRxPipelineConfig;
using simllm::rnic::RnicRxResult;
using simllm::rnic::RnicTransportService;
using simllm::rnic::WorkRequest;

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

    std::size_t failures() const noexcept { return failures_; }

private:
    std::size_t failures_{0};
};

constexpr std::uint32_t kQpn = 7;
constexpr std::uint64_t kPolicyToken = 31;
constexpr std::uint64_t kWqeCount = 6;
constexpr std::uint64_t kPayloadBytes = 8192;
constexpr Picoseconds kWireLatencyPs = 1050000;

// Accepts every extent with the same token sequence the facade's own port
// uses, so the oracle device and the facade device see one identical wire.
class OraclePort final : public NetworkPort {
public:
    struct Emitted {
        NetworkToken token{0};
        simllm::rnic::WqeId wqe_id{0};
        Picoseconds issued_at_ps{0};
    };

    NetworkPortCapabilities capabilities() const noexcept override {
        NetworkPortCapabilities caps;
        caps.abi_version = kNetworkPortAbiVersionV1;
        return caps;
    }

    NetworkSubmitResult trySubmit(
        const NetworkTxDescriptor& descriptor,
        Picoseconds now_ps) override {
        const NetworkToken token = next_token_++;
        emitted_.push_back(Emitted{token, descriptor.wqe_id, now_ps});
        return NetworkSubmitResult::accepted(token);
    }

    std::vector<Emitted> drain() {
        std::vector<Emitted> out;
        out.swap(emitted_);
        return out;
    }

private:
    NetworkToken next_token_{1};
    std::vector<Emitted> emitted_;
};

struct CompletionRow {
    std::uint64_t cqe_sequence{0};
    std::uint64_t wr_id{0};
    std::uint64_t wqe_id{0};
    std::uint64_t sq_sequence{0};
    std::uint64_t byte_count{0};
    std::uint64_t visible_at_ps{0};
    std::uint64_t polled_at_ps{0};
    std::uint32_t status{0};
};

bool sameRow(const CompletionRow& lhs, const CompletionRow& rhs) {
    return lhs.cqe_sequence == rhs.cqe_sequence && lhs.wr_id == rhs.wr_id
        && lhs.wqe_id == rhs.wqe_id && lhs.sq_sequence == rhs.sq_sequence
        && lhs.byte_count == rhs.byte_count
        && lhs.visible_at_ps == rhs.visible_at_ps
        && lhs.polled_at_ps == rhs.polled_at_ps && lhs.status == rhs.status;
}

std::optional<Picoseconds> earlier(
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

// Runs the reference stimulus through the C++ device directly.
std::vector<CompletionRow> runOracle(const RnicHwProfile& profile) {
    OraclePort port;
    RnicDeviceConfig config;
    config.identity.qpn = kQpn;
    config.identity.policy_context_token = kPolicyToken;
    config.work_queue.qpn = kQpn;
    config.work_queue.policy_context_token = kPolicyToken;
    config.work_queue.sq_depth = 4;
    config.work_queue.cq_depth = 8;
    config.work_queue.doorbell_service_ps = profile.doorbell_service_ps;
    config.work_queue.wqe_fetch_service_ps = profile.wqe_fetch_service_ps;
    config.work_queue.qpc_lookup_service_ps = profile.qpc_lookup_service_ps;
    config.work_queue.scheduler_service_ps = profile.scheduler_service_ps;
    config.work_queue.cqe_write_service_ps = profile.cqe_write_service_ps;
    config.network.enabled = true;
    RnicDeviceAttachments attachments;
    attachments.network_port = &port;
    RnicDevice device(config, attachments);

    std::map<Picoseconds, std::vector<std::pair<NetworkToken, std::uint64_t>>>
        wire;
    std::vector<CompletionRow> rows;
    std::uint64_t next_wr = 1;
    Picoseconds now_ps = 0;
    std::uint64_t completed = 0;
    std::size_t guard = 0;

    while (completed < kWqeCount) {
        if (++guard > 100000) {
            throw std::runtime_error("oracle loop did not converge");
        }
        bool posted = false;
        while (next_wr <= kWqeCount && device.occupiedSqEntries() < 4) {
            WorkRequest request;
            request.wr_id = next_wr;
            request.destination = 3;
            request.payload_bytes = kPayloadBytes;
            request.signaled = true;
            if (device.postSend(request, now_ps).status
                != PostStatus::Accepted) {
                break;
            }
            ++next_wr;
            posted = true;
        }
        if (posted) {
            device.ringDoorbell(now_ps);
        }
        for (const auto& emitted : port.drain()) {
            wire[emitted.issued_at_ps + kWireLatencyPs].push_back(
                std::make_pair(emitted.token, emitted.wqe_id));
        }
        device.progress(now_ps);
        for (const auto& emitted : port.drain()) {
            wire[emitted.issued_at_ps + kWireLatencyPs].push_back(
                std::make_pair(emitted.token, emitted.wqe_id));
        }
        for (const CompletionEntry& entry : device.pollCompletionQueue(
                 std::numeric_limits<std::size_t>::max(), now_ps)) {
            rows.push_back(CompletionRow{
                entry.cqe_sequence,
                entry.wr_id,
                entry.wqe_id,
                entry.sq_sequence,
                entry.byte_count,
                entry.visible_at_ps,
                entry.polled_at_ps,
                0});
            ++completed;
        }

        std::optional<Picoseconds> wire_time;
        if (!wire.empty()) {
            wire_time = wire.begin()->first;
        }
        const auto next = earlier(device.nextEventTime(), wire_time);
        if (!next.has_value()) {
            if (next_wr > kWqeCount && completed >= kWqeCount) {
                break;
            }
            throw std::runtime_error("oracle stalled with pending work");
        }
        now_ps = std::max(now_ps, *next);
        while (!wire.empty() && wire.begin()->first <= now_ps) {
            const Picoseconds due = wire.begin()->first;
            for (const auto& token_and_wqe : wire.begin()->second) {
                NetworkEvent event;
                event.kind = NetworkEventKind::Delivered;
                event.token = token_and_wqe.first;
                event.wqe_id = token_and_wqe.second;
                event.event_time_ps = due;
                device.onNetworkEvent(event);
            }
            wire.erase(wire.begin());
        }
    }
    device.validateInvariants();
    return rows;
}

// Runs the same stimulus through the C facade.
std::vector<CompletionRow> runFacade(
    const rnic_cm_profile& profile,
    bool trace_enabled,
    const std::string& trace_path,
    TestRunner& test) {
    rnic_cm_config config;
    std::memset(&config, 0, sizeof(config));
    config.version = SIMLLM_RNIC_CM_ABI_VERSION;
    config.qpn = kQpn;
    config.source = 0;
    config.policy_context_token = kPolicyToken;
    config.sq_depth = 4;
    config.cq_depth = 8;
    config.packetization = 0;
    config.trace_enabled = trace_enabled ? 1u : 0u;

    rnic_cm_device* device = rnic_cm_create(&profile, &config);
    if (device == nullptr) {
        throw std::runtime_error("facade construction failed");
    }

    std::map<Picoseconds, std::vector<std::uint64_t>> wire;
    std::vector<CompletionRow> rows;
    std::uint64_t next_wr = 1;
    Picoseconds now_ps = 0;
    std::uint64_t completed = 0;
    std::size_t guard = 0;
    std::vector<rnic_cm_packet> packets(16);
    std::vector<rnic_cm_cqe> cqes(16);

    const auto drain_tx = [&]() {
        std::size_t count = 0;
        do {
            test.check(
                rnic_cm_tx_next(device, packets.data(), packets.size(), &count)
                    == RNIC_CM_OK,
                "facade tx_next succeeds");
            for (std::size_t index = 0; index < count; ++index) {
                wire[packets[index].issued_at_ps + kWireLatencyPs].push_back(
                    packets[index].token);
            }
        } while (count == packets.size());
    };

    while (completed < kWqeCount) {
        if (++guard > 100000) {
            rnic_cm_destroy(device);
            throw std::runtime_error("facade loop did not converge");
        }
        bool posted = false;
        while (next_wr <= kWqeCount) {
            rnic_cm_wqe request;
            std::memset(&request, 0, sizeof(request));
            request.wr_id = next_wr;
            request.destination = 3;
            request.payload_bytes = kPayloadBytes;
            request.sge_count = 1;
            request.signaled = 1;
            std::uint64_t wqe_id = 0;
            const int status = rnic_cm_post(device, &request, now_ps, &wqe_id);
            if (status == RNIC_CM_ERROR_SQ_FULL) {
                break;
            }
            if (status != RNIC_CM_OK) {
                rnic_cm_destroy(device);
                throw std::runtime_error("facade post failed");
            }
            ++next_wr;
            posted = true;
        }
        if (posted) {
            rnic_cm_doorbell_batch batch;
            test.check(
                rnic_cm_doorbell(device, now_ps, &batch) == RNIC_CM_OK,
                "facade doorbell succeeds");
        }
        drain_tx();
        std::uint64_t changes = 0;
        test.check(
            rnic_cm_progress(device, now_ps, &changes) == RNIC_CM_OK,
            "facade progress succeeds");
        drain_tx();

        std::size_t polled = 0;
        test.check(
            rnic_cm_poll(device, cqes.data(), cqes.size(), now_ps, &polled)
                == RNIC_CM_OK,
            "facade poll succeeds");
        for (std::size_t index = 0; index < polled; ++index) {
            rows.push_back(CompletionRow{
                cqes[index].cqe_sequence,
                cqes[index].wr_id,
                cqes[index].wqe_id,
                cqes[index].sq_sequence,
                cqes[index].byte_count,
                cqes[index].visible_at_ps,
                cqes[index].polled_at_ps,
                cqes[index].status});
            ++completed;
        }

        std::uint64_t device_next = 0;
        const int has_next = rnic_cm_next_event_ps(device, &device_next);
        std::optional<Picoseconds> next;
        if (has_next == RNIC_CM_OK) {
            next = device_next;
        }
        if (!wire.empty()) {
            next = earlier(next, wire.begin()->first);
        }
        if (!next.has_value()) {
            if (next_wr > kWqeCount && completed >= kWqeCount) {
                break;
            }
            rnic_cm_destroy(device);
            throw std::runtime_error("facade stalled with pending work");
        }
        now_ps = std::max(now_ps, *next);
        while (!wire.empty() && wire.begin()->first <= now_ps) {
            const Picoseconds due = wire.begin()->first;
            for (const std::uint64_t token : wire.begin()->second) {
                rnic_cm_event_info event;
                std::memset(&event, 0, sizeof(event));
                event.kind = RNIC_CM_EVENT_EXTENT_DELIVERED;
                event.token = token;
                test.check(
                    rnic_cm_event(device, &event, due) == RNIC_CM_OK,
                    "facade delivery event accepted");
            }
            wire.erase(wire.begin());
        }
    }

    if (trace_enabled) {
        test.check(
            rnic_cm_trace(device, trace_path.c_str()) == RNIC_CM_OK,
            "facade trace written");
    }
    rnic_cm_destroy(device);
    return rows;
}

// Built from a separator character rather than a literal so no tracked source
// carries something that reads as an absolute path.
std::string joinPath(const std::string& directory, const std::string& name) {
    if (directory.empty()) {
        return name;
    }
    return directory + '/' + name;
}

std::string readFile(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream.is_open()) {
        throw std::runtime_error("cannot read " + path);
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return buffer.str();
}

void testProfile(TestRunner& test) {
    simllm::rnic::validateRnicHwProfile(kConnectX5_100G);
    simllm::rnic::validateRnicHwProfile(kConnectX7_400G);

    test.check(
        std::string(kConnectX5_100G.name) == "cx5_100g",
        "cx5 profile is named");
    test.check(
        kConnectX5_100G.link_bps == 100000000000ULL
            && kConnectX5_100G.goodput_bps == 97100000000ULL
            && kConnectX5_100G.mtu_bytes == 4096
            && kConnectX5_100G.wire_header_bytes == 64,
        "cx5 link group carries the measured constants");
    test.check(
        kConnectX5_100G.t_eff_ps == 4480000
            && kConnectX5_100G.doorbell_service_ps
                    + kConnectX5_100G.wqe_fetch_service_ps
                    + kConnectX5_100G.qpc_lookup_service_ps
                    + kConnectX5_100G.scheduler_service_ps
                    + kConnectX5_100G.cqe_write_service_ps
                    + kConnectX5_100G.wire_round_trip_floor_ps
                == kConnectX5_100G.t_eff_ps,
        "cx5 stage split reconstructs the lumped fixed offset");
    test.check(
        kConnectX5_100G.tx_pps_per_qp == 3870000
            && kConnectX5_100G.rx_pps_per_qp_ud == 5510000
            && kConnectX5_100G.rx_pps_per_nic == 9650000
            && kConnectX5_100G.sq_depth == 1024,
        "cx5 packet-rate and queue constants are the measured ones");
    test.check(
        kConnectX5_100G.evidence.goodput_bps
                == EvidenceClass::CalibratedOpaque
            && kConnectX5_100G.evidence.mtu_bytes == EvidenceClass::Documented
            && kConnectX5_100G.evidence.qpc_lookup_service_ps
                == EvidenceClass::Declared
            // The notification interval was the vendor default until the
            // slice-D study fitted it against the measured notification rate,
            // which is seventy times slower than that default allows. The
            // alpha gain beside it has no measurement to fit against and stays
            // declared.
            && kConnectX5_100G.evidence.cnp_min_interval_ps
                == EvidenceClass::CalibratedOpaque
            && kConnectX5_100G.evidence.dcqcn_alpha_gain_ppm
                == EvidenceClass::Declared
            && kConnectX5_100G.evidence.rx_pps_per_nic
                == EvidenceClass::Declared,
        "cx5 evidence classes match how each value was established");

    test.check(
        kConnectX7_400G.link_bps == 400000000000ULL
            && kConnectX7_400G.goodput_bps == 388400000000ULL
            && kConnectX7_400G.tx_pps_per_qp == 15480000
            && kConnectX7_400G.rx_pps_per_qp_ud == 22040000
            && kConnectX7_400G.internal_budget_bps == 788000000000ULL,
        "cx7 scales the link, goodput, packet-rate and threshold fields");
    test.check(
        kConnectX7_400G.t_eff_ps == kConnectX5_100G.t_eff_ps
            && kConnectX7_400G.mtu_bytes == kConnectX5_100G.mtu_bytes
            && kConnectX7_400G.wire_header_bytes
                == kConnectX5_100G.wire_header_bytes
            && kConnectX7_400G.sq_depth == kConnectX5_100G.sq_depth
            && kConnectX7_400G.rto_ps == kConnectX5_100G.rto_ps
            && kConnectX7_400G.pfc_enabled == kConnectX5_100G.pfc_enabled,
        "cx7 keeps the initiation, MTU, header, transport and flow-control "
        "fields");
    test.check(
        kConnectX7_400G.evidence.link_bps == EvidenceClass::Declared
            && kConnectX7_400G.evidence.goodput_bps == EvidenceClass::Declared
            && kConnectX7_400G.evidence.tx_pps_per_qp == EvidenceClass::Declared
            && kConnectX7_400G.evidence.mtu_bytes == EvidenceClass::Documented
            && kConnectX7_400G.evidence.t_eff_ps
                == EvidenceClass::CalibratedOpaque,
        "every scaled cx7 field is declared and every kept field is not");
    test.check(
        std::string(kConnectX7_400G.derived_from) == "cx5_100g"
            && kConnectX7_400G.derived_link_factor == 4,
        "cx7 names its base profile and factor");

    test.check(
        simllm::rnic::effectiveWireBps(kConnectX5_100G) == 98617187500ULL,
        "the effective wire rate delivers exactly the goodput at full MTU");
    test.check(
        simllm::rnic::packetsForMessage(kConnectX5_100G, 0) == 1
            && simllm::rnic::packetsForMessage(kConnectX5_100G, 1) == 1
            && simllm::rnic::packetsForMessage(kConnectX5_100G, 4096) == 1
            && simllm::rnic::packetsForMessage(kConnectX5_100G, 4097) == 2
            && simllm::rnic::packetsForMessage(kConnectX5_100G, 1048576)
                == 256,
        "MTU segmentation counts packets by ceiling");

    const std::string json =
        simllm::rnic::renderRnicHwProfileJson(kConnectX5_100G);
    test.check(
        json.find(kRnicHwProfileSchema) != std::string::npos
            && json.find("\"calibrated-opaque\"") != std::string::npos
            && json.find('.') == std::string::npos,
        "the profile record is schema tagged and has no floating point");
    test.check(
        simllm::rnic::rnicHwProfileSha256(kConnectX5_100G)
            == simllm::rnic::rnicHwProfileSha256(kConnectX5_100G),
        "the profile hash is reproducible");
    test.check(
        simllm::rnic::rnicHwProfileSha256(kConnectX5_100G)
            != simllm::rnic::rnicHwProfileSha256(kConnectX7_400G),
        "the two profiles hash differently");

    const auto record = simllm::rnic::makeRnicHwProfileRecord(kConnectX5_100G);
    test.check(
        record.schema == kRnicHwProfileSchema && record.name == "cx5_100g"
            && record.sha256.size() == 64,
        "the profile record carries its own schema, name and digest");

    // The profile record must not be the effective-hardware record: a policy
    // comparison identity and a hardware calibration identity are different
    // objects and must hash separately.
    OraclePort port;
    RnicDeviceConfig device_config;
    device_config.network.enabled = true;
    RnicDeviceAttachments attachments;
    attachments.network_port = &port;
    RnicDevice device(device_config, attachments);
    const std::string effective =
        simllm::rnic::renderEffectiveHardwareConfigJson(device);
    test.check(
        effective.find(kRnicHwProfileSchema) == std::string::npos
            && simllm::rnic::effectiveHardwareConfigSha256(device)
                != record.sha256,
        "the profile hash is separate from the effective-hardware hash");

    RnicHwProfile found;
    test.check(
        simllm::rnic::findRnicHwProfile("cx7_400g", &found)
            && found.link_bps == 400000000000ULL
            && !simllm::rnic::findRnicHwProfile("nonexistent", &found),
        "profiles are found by their stable names");

    RnicHwProfile broken = kConnectX5_100G;
    broken.qpc_lookup_service_ps += 1;
    test.expectThrowAs<std::invalid_argument>(
        [&broken]() { simllm::rnic::validateRnicHwProfile(broken); },
        "a stage split that does not reconstruct t_eff is rejected");
    RnicHwProfile overspeed = kConnectX5_100G;
    overspeed.goodput_bps = overspeed.link_bps + 1;
    test.expectThrowAs<std::invalid_argument>(
        [&overspeed]() { simllm::rnic::validateRnicHwProfile(overspeed); },
        "a goodput above the link rate is rejected");
}

void testAnomalyTable(
    TestRunner& test,
    const std::string& projection_path,
    const std::string& design_path) {
    test.check(
        kRnicAnomalyTable.size() == kRnicAnomalyRowCount
            && kRnicAnomalyRowCount == 19,
        "the anomaly table has the registered row count");

    std::vector<std::string> ids;
    for (const RnicAnomalyRow& row : kRnicAnomalyTable) {
        ids.push_back(row.id);
        const std::string kind_text = row.kind_text;
        const std::string kind = simllm::rnic::toString(row.kind);
        test.check(
            kind_text.rfind(kind, 0) == 0,
            std::string("row ") + row.id + " kind text starts with its kind");
        test.check(
            row.magnitude != nullptr && row.magnitude[0] != '\0',
            std::string("row ") + row.id + " carries a magnitude handle");
        test.check(
            row.evidence != nullptr && row.evidence[0] != '\0',
            std::string("row ") + row.id + " names its evidence");
    }
    std::vector<std::string> sorted = ids;
    std::sort(sorted.begin(), sorted.end());
    test.check(
        std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end()
            && ids == sorted,
        "anomaly ids are unique and in order");

    const std::string rendered =
        simllm::rnic::renderRnicAnomalyTableMarkdown();
    if (!projection_path.empty()) {
        const std::string committed = readFile(projection_path);
        test.check(
            rendered == committed,
            "the rendered anomaly table equals the committed projection byte "
            "for byte");
    }
    if (!design_path.empty()) {
        const std::string design = readFile(design_path);
        for (const RnicAnomalyRow& row : kRnicAnomalyTable) {
            const std::string line = simllm::rnic::renderRnicAnomalyRow(row);
            test.check(
                design.find(line) != std::string::npos,
                std::string("the design document still carries ") + row.id);
        }
    }
}

struct PipelineRun {
    Picoseconds last_completion_ps{0};
    std::uint64_t completions{0};
    std::uint64_t errors{0};
    std::uint64_t packets{0};
    std::uint64_t packets_dropped{0};
    std::uint64_t payload_bytes{0};
    std::uint64_t wire_bytes{0};
    std::uint64_t late_releases{0};
    Picoseconds first_packet_ps{0};
    Picoseconds last_packet_ps{0};
};

// Drives one closed-loop cell through the device with the transmit pipeline
// enabled and the v2 fake wire behind it.
PipelineRun runPipeline(
    const RnicHwProfile& profile,
    std::uint64_t message_bytes,
    std::size_t depth,
    std::uint64_t mtu_bytes,
    std::uint64_t messages,
    bool drop_first_packet) {
    simllm::rnic::testing::FakeV2NetworkConfig wire_config;
    wire_config.link_bps = profile.link_bps;
    wire_config.one_way_latency_ps = profile.wire_round_trip_floor_ps / 2;
    wire_config.capacity = 1 << 20;
    simllm::rnic::testing::FakeV2NetworkPort wire(wire_config);
    wire.setWireHeaderBytes(profile.wire_header_bytes);
    if (drop_first_packet) {
        wire.dropNext();
    }

    RnicDeviceConfig config;
    config.identity.qpn = kQpn;
    config.identity.policy_context_token = kPolicyToken;
    config.work_queue.qpn = kQpn;
    config.work_queue.policy_context_token = kPolicyToken;
    config.work_queue.sq_depth = depth;
    config.work_queue.cq_depth = depth * 2;
    config.work_queue.doorbell_service_ps = profile.doorbell_service_ps;
    config.work_queue.wqe_fetch_service_ps = profile.wqe_fetch_service_ps;
    config.work_queue.qpc_lookup_service_ps = profile.qpc_lookup_service_ps;
    config.work_queue.scheduler_service_ps = profile.scheduler_service_ps;
    config.work_queue.cqe_write_service_ps = profile.cqe_write_service_ps;
    config.network.enabled = true;
    config.network.abi_version = simllm::rnic::kNetworkPortAbiVersionV2;
    config.network.packetization.enabled = true;
    config.network.packetization.mtu_bytes = mtu_bytes;
    config.network.packetization.wire_header_bytes = profile.wire_header_bytes;
    config.network.packetization.max_inflight_wqes = depth;
    const std::uint64_t wire_bps = simllm::rnic::effectiveWireBps(profile);
    config.network.packetization.wire_bps_per_qp = wire_bps;
    config.network.packetization.wire_bps_per_nic = wire_bps;
    config.network.packetization.message_rate_per_qp = profile.tx_pps_per_qp;
    config.network.packetization.message_rate_per_nic = profile.tx_pps_per_nic;
    RnicDeviceAttachments attachments;
    attachments.network_port = &wire;
    RnicDevice device(config, attachments);

    PipelineRun run;
    std::uint64_t next_wr = 1;
    Picoseconds now_ps = 0;
    std::size_t guard = 0;
    while (run.completions + run.errors < messages) {
        if (++guard > 4000000) {
            throw std::runtime_error("pipeline loop did not converge");
        }
        for (const NetworkEvent& event : wire.takeDue(now_ps)) {
            device.onNetworkEvent(event);
        }
        bool posted = false;
        while (next_wr <= messages && device.occupiedSqEntries() < depth) {
            WorkRequest request;
            request.wr_id = next_wr;
            request.destination = 3;
            request.payload_bytes = message_bytes;
            request.signaled = true;
            if (device.postSend(request, now_ps).status
                != PostStatus::Accepted) {
                break;
            }
            ++next_wr;
            posted = true;
        }
        if (posted) {
            device.ringDoorbell(now_ps);
        }
        device.progress(now_ps);
        for (const CompletionEntry& entry : device.pollCompletionQueue(
                 std::numeric_limits<std::size_t>::max(), now_ps)) {
            if (entry.status == simllm::rnic::CompletionStatus::Success) {
                ++run.completions;
            } else {
                ++run.errors;
            }
            run.last_completion_ps = entry.polled_at_ps;
        }
        const auto next = earlier(device.nextEventTime(), wire.nextEventTime());
        if (!next.has_value()) {
            // The endpoint is idle. If work is still waiting to be posted,
            // the next stimulus is the post itself, at this same timestamp.
            if (next_wr <= messages) {
                continue;
            }
            break;
        }
        now_ps = std::max(now_ps, *next);
    }
    device.validateInvariants();

    const simllm::rnic::RnicTxPipeline* pipeline = device.txPipeline();
    run.packets = pipeline->counters().packets_issued;
    run.packets_dropped = pipeline->counters().packets_dropped;
    run.payload_bytes = pipeline->counters().payload_bytes;
    run.wire_bytes = pipeline->counters().wire_bytes;
    run.late_releases = pipeline->counters().late_releases;
    for (const simllm::rnic::WqeRecord& record : device.records()) {
        if (record.timeline.first_packet_at_ps.has_value()) {
            if (run.first_packet_ps == 0) {
                run.first_packet_ps = *record.timeline.first_packet_at_ps;
            }
            run.last_packet_ps = *record.timeline.last_packet_at_ps;
        }
    }
    return run;
}

void testTxPipeline(TestRunner& test) {
    const RnicHwProfile& profile = kConnectX5_100G;

    RnicDeviceConfig defaults;
    test.check(
        defaults.network.abi_version
                == simllm::rnic::kNetworkPortAbiVersionV1
            && !defaults.network.packetization.enabled,
        "the default network configuration is the unchanged v1 path");

    const PipelineRun one = runPipeline(profile, 1048576, 1, 4096, 1, false);
    test.check(
        one.completions == 1 && one.errors == 0 && one.packets == 256
            && one.packets_dropped == 0 && one.payload_bytes == 1048576
            && one.wire_bytes == 1048576 + 256 * 64,
        "one 1 MiB message segments into 256 MTU packets with header bytes");
    test.check(
        one.late_releases == 0,
        "an event-stepping caller never forces a late packet release");
    test.check(
        one.first_packet_ps != 0 && one.last_packet_ps > one.first_packet_ps,
        "first and last packet issue come from real TX-start events");

    // Depth-1 closed form: the lumped fixed offset plus the paced
    // serialization of the message. The wire serializes the last packet at the
    // link rate rather than the pacer rate, which is the only residual.
    const double serialization = static_cast<double>(one.wire_bytes) * 8.0
        / static_cast<double>(simllm::rnic::effectiveWireBps(profile));
    const double expected = static_cast<double>(profile.t_eff_ps) / 1e12
        + serialization;
    const double measured = static_cast<double>(one.last_completion_ps) / 1e12;
    test.check(
        measured > expected * 0.99 && measured < expected * 1.01,
        "a depth-1 message costs the lumped offset plus its paced wire time");

    const PipelineRun ragged = runPipeline(profile, 5000, 1, 4096, 1, false);
    test.check(
        ragged.packets == 2 && ragged.payload_bytes == 5000
            && ragged.wire_bytes == 5000 + 2 * 64,
        "a ragged message segments into a full packet and a short one");

    const PipelineRun empty = runPipeline(profile, 0, 1, 4096, 1, false);
    test.check(
        empty.packets == 1 && empty.payload_bytes == 0
            && empty.wire_bytes == 64,
        "a zero-byte message is still one packet of header bytes");

    const PipelineRun dropped = runPipeline(profile, 8192, 1, 4096, 1, true);
    test.check(
        dropped.errors == 1 && dropped.completions == 0
            && dropped.packets_dropped == 1,
        "a dropped packet retires its WQE with a transport error");

    // Depth raises throughput because the window, not the fixed offset, is
    // what a deep queue removes. Small messages then run into the pacer.
    const PipelineRun shallow = runPipeline(profile, 8192, 1, 4096, 64, false);
    const PipelineRun deep = runPipeline(profile, 8192, 64, 4096, 64, false);
    test.check(
        deep.last_completion_ps < shallow.last_completion_ps,
        "a deeper outstanding-work window finishes the same bytes sooner");
    const double deep_bps = 64.0 * 8192.0 * 8.0
        / (static_cast<double>(deep.last_completion_ps) / 1e12);
    test.check(
        deep_bps < static_cast<double>(profile.goodput_bps) * 1.001,
        "a saturated pipeline never exceeds the profile goodput ceiling");

    const PipelineRun paced = runPipeline(profile, 1024, 64, 4096, 512, false);
    const double packet_rate = 512.0
        / (static_cast<double>(paced.last_completion_ps) / 1e12);
    test.check(
        packet_rate < static_cast<double>(profile.tx_pps_per_qp) * 1.02,
        "the per-QP message-rate ceiling caps small messages");

    // Configuration must fail closed rather than resolve a contradiction.
    const auto expectRejected = [&test](
                                    RnicDeviceConfig config,
                                    NetworkPort* port,
                                    const std::string& message) {
        RnicDeviceAttachments attachments;
        attachments.network_port = port;
        test.expectThrowAs<std::invalid_argument>(
            [&config, &attachments]() {
                RnicDevice device(config, attachments);
            },
            message);
    };
    simllm::rnic::testing::FakeV2NetworkPort wire(
        simllm::rnic::testing::FakeV2NetworkConfig{});
    RnicDeviceConfig mismatched;
    mismatched.network.enabled = true;
    mismatched.network.abi_version = simllm::rnic::kNetworkPortAbiVersionV2;
    expectRejected(mismatched, &wire, "ABI v2 without a packetizer is refused");
    RnicDeviceConfig orphan;
    orphan.network.enabled = true;
    orphan.network.packetization.enabled = true;
    expectRejected(
        orphan, &wire, "a packetizer without ABI v2 is refused");
    RnicDeviceConfig detached;
    detached.network.enabled = false;
    detached.network.abi_version = simllm::rnic::kNetworkPortAbiVersionV2;
    detached.network.packetization.enabled = true;
    expectRejected(
        detached, nullptr, "a packetizer without an external port is refused");

    simllm::rnic::testing::FakeNetworkPort flow_extent_port(4, 0);
    RnicDeviceConfig v1_only;
    v1_only.network.enabled = true;
    v1_only.network.abi_version = simllm::rnic::kNetworkPortAbiVersionV2;
    v1_only.network.packetization.enabled = true;
    expectRejected(
        v1_only,
        &flow_extent_port,
        "a packetizer over a flow-extent port is refused");
}

void testFacade(TestRunner& test, const std::string& scratch_dir) {
    rnic_cm_profile profile;
    test.check(
        rnic_cm_profile_preset("cx5_100g", &profile) == RNIC_CM_OK,
        "the facade exposes the measured preset");
    test.check(
        rnic_cm_profile_preset("nope", &profile) == RNIC_CM_ERROR_ARGUMENT
            && rnic_cm_profile_preset("cx5_100g", &profile) == RNIC_CM_OK,
        "an unknown preset name is refused");

    char digest[65];
    test.check(
        rnic_cm_profile_sha256(&profile, digest, sizeof(digest)) == RNIC_CM_OK
            && std::string(digest)
                == simllm::rnic::rnicHwProfileSha256(kConnectX5_100G),
        "the facade digest equals the native profile digest");
    test.check(
        rnic_cm_profile_sha256(&profile, digest, 8) == RNIC_CM_ERROR_ARGUMENT,
        "a short digest buffer is refused");

    rnic_cm_profile derived;
    test.check(
        rnic_cm_profile_preset("cx7_400g", &derived) == RNIC_CM_OK
            && rnic_cm_profile_sha256(&derived, digest, sizeof(digest))
                == RNIC_CM_OK
            && std::string(digest)
                == simllm::rnic::rnicHwProfileSha256(kConnectX7_400G),
        "the derived preset round-trips through the facade with its identity");

    const std::vector<CompletionRow> oracle = runOracle(kConnectX5_100G);
    const std::vector<CompletionRow> facade =
        runFacade(profile, false, std::string(), test);
    test.check(
        oracle.size() == kWqeCount && facade.size() == oracle.size(),
        "both drivers complete every work request");
    bool identical = oracle.size() == facade.size();
    for (std::size_t index = 0; identical && index < oracle.size(); ++index) {
        identical = sameRow(oracle[index], facade[index]);
    }
    test.check(
        identical,
        "the facade reproduces the C++ device timestamps exactly");

    const std::string prefix =
        scratch_dir.empty() ? std::string(".") : scratch_dir;
    const std::string trace_a = joinPath(prefix, "rnic_cmodel_trace_a.txt");
    const std::string trace_b = joinPath(prefix, "rnic_cmodel_trace_b.txt");
    const std::vector<CompletionRow> replay_a =
        runFacade(profile, true, trace_a, test);
    const std::vector<CompletionRow> replay_b =
        runFacade(profile, true, trace_b, test);
    bool replay_identical = replay_a.size() == replay_b.size();
    for (std::size_t index = 0; replay_identical && index < replay_a.size();
         ++index) {
        replay_identical = sameRow(replay_a[index], replay_b[index]);
    }
    test.check(replay_identical, "replayed completions are identical");
    const std::string bytes_a = readFile(trace_a);
    const std::string bytes_b = readFile(trace_b);
    test.check(
        !bytes_a.empty() && bytes_a == bytes_b,
        "two identical stimulus sequences produce byte-identical traces");
    test.check(
        bytes_a.find("create profile=cx5_100g") != std::string::npos
            && bytes_a.find(" packet ") != std::string::npos
            && bytes_a.find(" cqe ") != std::string::npos,
        "the trace records stimulus and observed transitions");

    rnic_cm_config config;
    std::memset(&config, 0, sizeof(config));
    config.version = SIMLLM_RNIC_CM_ABI_VERSION;
    config.qpn = kQpn;
    config.policy_context_token = kPolicyToken;
    config.sq_depth = 4;
    config.cq_depth = 8;
    config.version = SIMLLM_RNIC_CM_ABI_VERSION + 1;
    test.check(
        rnic_cm_create(&profile, &config) == nullptr,
        "an unsupported facade config version is refused");
    config.version = SIMLLM_RNIC_CM_ABI_VERSION;
    config.sq_depth = 0;
    test.check(
        rnic_cm_create(&profile, &config) == nullptr,
        "a zero send-queue depth is refused");

    config.sq_depth = 4;
    rnic_cm_device* device = rnic_cm_create(&profile, &config);
    test.check(device != nullptr, "the facade constructs with a valid config");
    if (device != nullptr) {
        rnic_cm_packet packet;
        std::memset(&packet, 0, sizeof(packet));
        test.check(
            rnic_cm_rx_packet(device, &packet, 0, nullptr)
                == RNIC_CM_ERROR_UNSUPPORTED,
            "the receive entry point fails closed without its pipeline");
        rnic_cm_event_info event;
        std::memset(&event, 0, sizeof(event));
        event.kind = RNIC_CM_EVENT_EXTENT_DELIVERED;
        event.token = 99;
        test.check(
            rnic_cm_event(device, &event, 0) == RNIC_CM_ERROR_ARGUMENT,
            "an unknown token is refused");
        event.kind = RNIC_CM_EVENT_ECN_MARKED;
        test.check(
            rnic_cm_event(device, &event, 0) == RNIC_CM_ERROR_UNSUPPORTED,
            "a control event is refused until rate control lands");
        rnic_cm_counter_set counters;
        test.check(
            rnic_cm_counters(device, &counters) == RNIC_CM_OK
                && counters.posted_wqes == 0 && counters.tx_packets == 0,
            "counters read back zeroed on a fresh device");
        test.check(
            rnic_cm_trace(device, joinPath(prefix, "unused.txt").c_str())
                == RNIC_CM_ERROR_STATE,
            "a trace request without tracing enabled is refused");
        rnic_cm_destroy(device);
    }
    test.check(
        rnic_cm_post(nullptr, nullptr, 0, nullptr) == RNIC_CM_ERROR_ARGUMENT,
        "a null handle is refused rather than dereferenced");
    rnic_cm_destroy(nullptr);
}

// One RC data packet as the responder sees it.
RnicRxPacket rcPacket(std::uint32_t psn, std::uint64_t payload_bytes) {
    RnicRxPacket packet;
    packet.qpn = 7;
    packet.source = 1;
    packet.psn = psn;
    packet.payload_bytes = payload_bytes;
    packet.wire_bytes = payload_bytes + 64;
    packet.service = RnicTransportService::ReliableConnected;
    return packet;
}

void testIngressMeter(TestRunner& test) {
    // An unbounded meter never discards, whatever the offer.
    {
        RnicRxPipelineConfig config;
        config.enabled = true;
        RnicRxPipeline pipeline(config);
        for (std::uint32_t index = 0; index < 64; ++index) {
            pipeline.onPacket(rcPacket(index, 4096), index);
        }
        test.check(
            pipeline.nicCounters().rx_discards_phy == 0
                && pipeline.counters().packets_delivered == 64,
            "an unbounded ingress meter admits every packet");
        pipeline.validateInvariants();
    }

    // A bounded meter overflows once the offer outruns the drain, and the
    // overflow is silent: nothing is sent back and the sequence counters do
    // not move.
    {
        RnicRxPipelineConfig config;
        config.enabled = true;
        config.ingress_bytes = 4 * 4160;
        config.drain_bps = 1;  // effectively no drain over the test window
        RnicRxPipeline pipeline(config);
        std::uint64_t silent = 0;
        for (std::uint32_t index = 0; index < 8; ++index) {
            const RnicRxResult result = pipeline.onPacket(rcPacket(index, 4096), 0);
            if (result.outcome == RnicRxOutcome::DiscardedSilently) {
                ++silent;
                test.check(
                    !result.has_reply,
                    "an ingress overflow makes no reply at all");
            }
        }
        test.check(silent == 4, "a four-packet buffer admits exactly four");
        test.check(
            pipeline.nicCounters().rx_discards_phy == 4
                && pipeline.nicCounters().rx_prio0_discards == 4,
            "an overflow lands on rx_discards_phy and its priority mirror");
        test.check(
            pipeline.nicCounters().out_of_sequence == 0,
            "an ingress overflow leaves the sequence counter alone");
        pipeline.validateInvariants();
    }

    // The drain empties the buffer, so the same offer spread over time is
    // clean. This is the drain window, in miniature.
    {
        RnicRxPipelineConfig config;
        config.enabled = true;
        config.ingress_bytes = 4 * 4160;
        config.drain_bps = 100000000000ULL;
        RnicRxPipeline pipeline(config);
        Picoseconds now = 0;
        for (std::uint32_t index = 0; index < 64; ++index) {
            pipeline.onPacket(rcPacket(index, 4096), now);
            now += 1000000;  // one microsecond, far above the drain time
        }
        test.check(
            pipeline.nicCounters().rx_discards_phy == 0,
            "a gap long enough to drain the buffer removes every discard");
        pipeline.validateInvariants();
    }
}

void testReceiveProcessor(TestRunner& test) {
    // The UD ceiling caps delivery and discards the excess silently, with no
    // sequence check and no reply of any kind.
    {
        RnicRxPipelineConfig config;
        config.enabled = true;
        config.ud_pps_per_qp = 1000000;  // one packet per microsecond
        RnicRxPipeline pipeline(config);
        std::uint64_t delivered = 0;
        for (std::uint32_t index = 0; index < 100; ++index) {
            RnicRxPacket packet = rcPacket(index, 2048);
            packet.service = RnicTransportService::Unreliable;
            // Offered at four times the ceiling.
            const RnicRxResult result =
                pipeline.onPacket(packet, index * 250000ULL);
            if (result.outcome == RnicRxOutcome::Delivered) {
                ++delivered;
            }
            test.check(!result.has_reply, "an unreliable datagram is not acknowledged");
        }
        test.check(
            delivered >= 24 && delivered <= 26,
            "a UD receive ceiling delivers about one packet in four");
        test.check(
            pipeline.nicCounters().rx_discards_phy == 100 - delivered
                && pipeline.nicCounters().out_of_sequence == 0,
            "UD loss beyond the ceiling is silent and leaves no transport trace");
        pipeline.validateInvariants();
    }

    // The RC responder acknowledges in sequence, NAKs once per epoch, and
    // re-acknowledges a duplicate.
    {
        RnicRxPipelineConfig config;
        config.enabled = true;
        RnicRxPipeline pipeline(config);
        const RnicRxResult first = pipeline.onPacket(rcPacket(0, 4096), 0);
        test.check(
            first.outcome == RnicRxOutcome::Delivered && first.has_reply
                && first.reply_kind == simllm::rnic::NetworkPacketKind::Ack
                && first.reply_psn == 0,
            "an in-sequence packet is delivered and acknowledged");
        // Sequence number one never arrives.
        const RnicRxResult gap = pipeline.onPacket(rcPacket(2, 4096), 1);
        test.check(
            gap.outcome == RnicRxOutcome::DiscardedOutOfSequence
                && gap.has_reply
                && gap.reply_kind == simllm::rnic::NetworkPacketKind::Nak
                && gap.reply_psn == 1,
            "the first out-of-sequence packet NAKs the number still expected");
        const RnicRxResult again = pipeline.onPacket(rcPacket(3, 4096), 2);
        test.check(
            again.outcome == RnicRxOutcome::DiscardedOutOfSequence
                && !again.has_reply,
            "one NAK per recovery epoch, not one per discarded packet");
        test.check(
            pipeline.nicCounters().out_of_sequence == 1,
            "the responder counts one out-of-sequence event per epoch");
        const RnicRxResult repair = pipeline.onPacket(rcPacket(1, 4096), 3);
        test.check(
            repair.outcome == RnicRxOutcome::Delivered,
            "the replay of the missing number is accepted");
        const RnicRxResult duplicate = pipeline.onPacket(rcPacket(0, 4096), 4);
        test.check(
            duplicate.outcome == RnicRxOutcome::DiscardedDuplicate
                && duplicate.has_reply
                && duplicate.reply_kind == simllm::rnic::NetworkPacketKind::Ack,
            "a duplicate is dropped and re-acknowledged");
        pipeline.validateInvariants();
    }
}

// Drives one requester through the two-endpoint fake against one responder
// until every message completes, and reports what the run cost.
struct TransportRun {
    std::uint64_t completions{0};
    std::uint64_t errors{0};
    std::uint64_t packets_issued{0};
    std::uint64_t retransmitted{0};
    std::uint64_t recovery_episodes{0};
    std::uint64_t timeouts{0};
    Picoseconds last_completion_ps{0};
    simllm::rnic::RnicNicCounters requester;
    simllm::rnic::RnicNicCounters responder;
};

TransportRun runTransport(
    const simllm::rnic::testing::FakeV2FabricConfig& fabric_config,
    const RnicRxPipelineConfig& receive_config,
    std::uint64_t messages,
    std::uint64_t message_bytes,
    Picoseconds rto_ps,
    bool counts_local_ack_timeout) {
    simllm::rnic::testing::FakeV2Fabric fabric(fabric_config);
    RnicRxPipeline responder(receive_config);

    RnicDeviceConfig config;
    config.identity.qpn = 7;
    config.work_queue.qpn = 7;
    config.work_queue.source = 1;
    config.work_queue.sq_depth = 64;
    config.work_queue.cq_depth = 128;
    config.work_queue.doorbell_service_ps = 40000;
    config.work_queue.wqe_fetch_service_ps = 40000;
    config.work_queue.qpc_lookup_service_ps = 2220000;
    config.work_queue.scheduler_service_ps = 40000;
    config.work_queue.cqe_write_service_ps = 40000;
    config.network.enabled = true;
    config.network.abi_version = simllm::rnic::kNetworkPortAbiVersionV2;
    config.network.packetization.enabled = true;
    config.network.packetization.mtu_bytes = 4096;
    config.network.packetization.wire_header_bytes = 64;
    config.network.packetization.max_inflight_wqes = 64;
    config.network.packetization.wire_bps_per_qp = 98617190000ULL;
    config.network.packetization.wire_bps_per_nic = 98617190000ULL;
    config.network.packetization.transport_enabled = true;
    config.network.packetization.rto_ps = rto_ps;
    config.network.packetization.counts_local_ack_timeout =
        counts_local_ack_timeout;

    RnicDeviceAttachments attachments;
    attachments.network_port = &fabric;
    RnicDevice device(config, attachments);

    TransportRun run;
    Picoseconds now = 0;
    std::uint64_t posted = 0;
    std::uint64_t guard = 0;
    while (run.completions + run.errors < messages) {
        if (++guard > 4000000) {
            throw std::runtime_error("transport test did not converge");
        }
        fabric.deliverDue(responder, now);
        for (const auto& reply : fabric.takeRepliesDue(now)) {
            device.onTransportPacket(reply, now);
        }
        for (const NetworkEvent& event : fabric.takeDue(now)) {
            device.onNetworkEvent(event);
        }
        bool any = false;
        while (posted < messages && device.occupiedSqEntries() < 32) {
            WorkRequest request;
            request.wr_id = posted + 1;
            request.destination = 2;
            request.payload_bytes = message_bytes;
            request.signaled = true;
            if (device.postSend(request, now).status != PostStatus::Accepted) {
                break;
            }
            ++posted;
            any = true;
        }
        if (any) {
            device.ringDoorbell(now);
        }
        device.progress(now);
        for (const CompletionEntry& entry :
             device.pollCompletionQueue(64, now)) {
            if (entry.status == simllm::rnic::CompletionStatus::Success) {
                ++run.completions;
            } else {
                ++run.errors;
            }
            run.last_completion_ps = entry.polled_at_ps;
        }
        std::optional<Picoseconds> next = device.nextEventTime();
        const std::optional<Picoseconds> wire = fabric.nextEventTime();
        if (wire.has_value() && (!next.has_value() || *wire < *next)) {
            next = wire;
        }
        if (!next.has_value()) {
            if (posted < messages) {
                continue;
            }
            break;
        }
        now = std::max(now, *next);
    }
    device.validateInvariants();
    const simllm::rnic::RnicTxPipeline* pipeline = device.txPipeline();
    run.packets_issued = pipeline->counters().packets_issued;
    run.retransmitted = pipeline->counters().packets_retransmitted;
    run.recovery_episodes = pipeline->counters().recovery_episodes;
    run.timeouts = pipeline->counters().timeouts;
    run.requester = pipeline->nicCounters();
    run.responder = responder.nicCounters();
    return run;
}

void testRequesterTransport(TestRunner& test) {
    simllm::rnic::testing::FakeV2FabricConfig fabric;
    fabric.forward.link_bps = 100000000000ULL;
    fabric.forward.one_way_latency_ps = 1050000;
    fabric.reverse.link_bps = 100000000000ULL;
    fabric.reverse.one_way_latency_ps = 1050000;

    RnicRxPipelineConfig receive;
    receive.enabled = true;

    // A lossless wire completes everything with nothing resent.
    {
        const TransportRun run = runTransport(fabric, receive, 8, 65536, 0, false);
        test.check(
            run.completions == 8 && run.errors == 0,
            "a lossless two-endpoint run completes every message");
        test.check(
            run.retransmitted == 0 && run.requester.packet_seq_err == 0
                && run.responder.out_of_sequence == 0,
            "a lossless run resends nothing and moves no error counter");
        test.check(
            run.packets_issued == 8 * 16,
            "a lossless run issues exactly one attempt per packet");
    }

    // A deterministic one in sixteen fabric loss is recovered by go-back-N,
    // and the requester's sequence-error count matches the responder's
    // out-of-sequence count one for one.
    {
        simllm::rnic::testing::FakeV2FabricConfig lossy = fabric;
        lossy.loss.mode = simllm::rnic::testing::FakeLossMode::Deterministic;
        lossy.loss.period = 16;
        const TransportRun run = runTransport(lossy, receive, 8, 65536, 0, false);
        test.check(
            run.completions == 8 && run.errors == 0,
            "go-back-N recovers every message across a lossy wire");
        test.check(
            run.retransmitted > 0 && run.packets_issued > 8 * 16,
            "recovery costs real retransmissions on the wire");
        test.check(
            run.requester.packet_seq_err == run.responder.out_of_sequence
                && run.requester.packet_seq_err > 0,
            "the requester's sequence errors track the responder's one for one");
        test.check(
            run.requester.roce_adp_retrans >= run.requester.packet_seq_err,
            "every recovery episode retransmits at least one packet");
        test.check(
            run.requester.local_ack_timeout_err == 0,
            "firmware 16.32 reports zero on local_ack_timeout_err");
        test.check(
            run.responder.np_ecn_marked_roce_packets == 0
                && run.responder.rx_pause_ctrl_phy == 0
                && run.responder.rx_out_of_buffer == 0,
            "the counters the campaign measured inert stay inert");
    }

    // The same stimulus on firmware 16.31 differs in exactly one counter,
    // and only when the loss is a tail the responder can never NAK.
    {
        simllm::rnic::testing::FakeV2FabricConfig tail = fabric;
        tail.loss.mode = simllm::rnic::testing::FakeLossMode::Deterministic;
        // One two-packet message whose second packet is lost. Nothing follows
        // it, so the responder never sees a gap and never NAKs: the only way
        // out is the retransmission timer.
        tail.loss.period = 2;
        const TransportRun without =
            runTransport(tail, receive, 1, 8192, 1000000000ULL, false);
        const TransportRun with =
            runTransport(tail, receive, 1, 8192, 1000000000ULL, true);
        test.check(
            without.completions == 1 && with.completions == 1,
            "the timeout path completes the run on both firmwares");
        test.check(
            without.timeouts == with.timeouts,
            "the firmware variant changes no behaviour, only a counter");
        test.check(
            without.requester.local_ack_timeout_err == 0
                && with.requester.local_ack_timeout_err == with.timeouts,
            "firmware 16.31 counts every timeout and 16.32 counts none");
        test.check(
            with.timeouts > 0,
            "a loss with nothing behind it is recovered by the timer");
    }
}

void testReceiveFacade(TestRunner& test) {
    rnic_cm_profile profile;
    if (rnic_cm_profile_preset("cx5_100g", &profile) != RNIC_CM_OK) {
        test.check(false, "the cx5 preset is available to the receive facade");
        return;
    }
    rnic_cm_config config;
    std::memset(&config, 0, sizeof(config));
    config.version = SIMLLM_RNIC_CM_ABI_VERSION;
    config.qpn = 7;
    config.policy_context_token = 1;
    config.sq_depth = 16;
    config.cq_depth = 32;
    config.packetization = 1;
    config.receive = 1;

    rnic_cm_device* device = rnic_cm_create(&profile, &config);
    test.check(device != nullptr, "the facade constructs with the receive half");
    if (device == nullptr) {
        return;
    }
    rnic_cm_packet packet;
    std::memset(&packet, 0, sizeof(packet));
    packet.qpn = 7;
    packet.destination = 2;
    packet.psn = 0;
    packet.payload_bytes = 4096;
    packet.wire_bytes = 4160;
    packet.kind = RNIC_CM_PACKET_DATA;
    packet.service = RNIC_CM_SERVICE_RC;
    rnic_cm_rx_result result;
    test.check(
        rnic_cm_rx_packet(device, &packet, 0, &result) == RNIC_CM_OK
            && result.outcome == RNIC_CM_RX_DELIVERED
            && result.has_reply == 1
            && result.reply_kind == RNIC_CM_PACKET_ACK,
        "the receive entry point delivers and acknowledges an in-sequence packet");
    packet.psn = 4;
    // Half a microsecond later, which is above the profile's per-NIC receive
    // packet interval, so the sequence check is what decides this packet.
    test.check(
        rnic_cm_rx_packet(device, &packet, 500000, &result) == RNIC_CM_OK
            && result.outcome == RNIC_CM_RX_DISCARDED_OUT_OF_SEQUENCE
            && result.reply_kind == RNIC_CM_PACKET_NAK
            && result.reply_psn == 1,
        "the receive entry point NAKs a gap at the number it still expects");

    rnic_cm_nic_counter_set counters;
    test.check(
        rnic_cm_nic_counters(device, &counters) == RNIC_CM_OK
            && counters.out_of_sequence == 1
            && counters.rx_packets_phy == 2
            && counters.np_ecn_marked_roce_packets == 0
            && counters.rx_pause_ctrl_phy == 0
            && counters.rx_out_of_buffer == 0,
        "the NIC-named counter facade reports the responder and stays inert");
    rnic_cm_destroy(device);

    // Without the receive configuration the entry point still fails closed.
    config.receive = 0;
    rnic_cm_device* plain = rnic_cm_create(&profile, &config);
    test.check(plain != nullptr, "the facade still constructs without receive");
    if (plain != nullptr) {
        test.check(
            rnic_cm_rx_packet(plain, &packet, 0, nullptr)
                == RNIC_CM_ERROR_UNSUPPORTED,
            "the receive entry point fails closed when it is not configured");
        rnic_cm_destroy(plain);
    }

    // A receive configuration without packetization has nothing to check a
    // sequence number against, so it is refused rather than half built.
    config.receive = 1;
    config.packetization = 0;
    test.check(
        rnic_cm_create(&profile, &config) == nullptr,
        "a receive pipeline without packetization is refused");
}

void testControlFacadeAndNicPacer(TestRunner& test) {
    // ABI v1 struct layouts stay pinned byte for byte.
    test.check(
        sizeof(rnic_cm_event_info) == 24,
        "rnic_cm_event_info keeps its 24-byte ABI v1 layout");

    rnic_cm_profile cx5;
    if (rnic_cm_profile_preset("cx5_100g", &cx5) != RNIC_CM_OK) {
        test.check(false, "cx5_100g preset loads");
        return;
    }

    rnic_cm_config cc_cfg;
    std::memset(&cc_cfg, 0, sizeof(cc_cfg));
    cc_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cc_cfg.qpn = 11;
    cc_cfg.source = 1;
    cc_cfg.policy_context_token = 11;
    cc_cfg.sq_depth = 16;
    cc_cfg.cq_depth = 32;
    cc_cfg.packetization = 1;
    cc_cfg.receive = 1;
    cc_cfg.congestion_control = 1;
    cc_cfg.max_inflight_wqes = 16;

    rnic_cm_device* controlled = rnic_cm_create(&cx5, &cc_cfg);
    test.check(controlled != nullptr, "congestion-controlled endpoint builds");
    if (controlled != nullptr) {
        rnic_cm_event_info rate_ev;
        std::memset(&rate_ev, 0, sizeof(rate_ev));
        rate_ev.kind = RNIC_CM_EVENT_RATE_UPDATED;
        rate_ev.token = 0;
        test.check(
            rnic_cm_event(controlled, &rate_ev, 1000) == RNIC_CM_ERROR_ARGUMENT,
            "rate update rejects zero target rate");
        rate_ev.token = 20000000000ULL;
        test.check(
            rnic_cm_event(controlled, &rate_ev, 1000) == RNIC_CM_OK,
            "rate update reaches the reaction gate");
        rnic_cm_nic_counter_set nic;
        test.check(
            rnic_cm_nic_counters(controlled, &nic) == RNIC_CM_OK
                && nic.rp_current_rate_bps == 20000000000ULL
                && nic.rp_min_rate_bps == 20000000000ULL
                && nic.rp_cnp_handled == 0,
            "rate update sets standing rate without moving CNP counters");

        // Default cx5_100g has pfc_enabled == 0, so pause events and packets fail closed.
        rnic_cm_event_info pfc_ev;
        std::memset(&pfc_ev, 0, sizeof(pfc_ev));
        pfc_ev.kind = RNIC_CM_EVENT_PFC_PAUSED;
        pfc_ev.token = 5000000ULL;
        test.check(
            rnic_cm_event(controlled, &pfc_ev, 2000)
                == RNIC_CM_ERROR_UNSUPPORTED,
            "PFC pause fails closed when profile pfc_enabled is 0");
        test.check(
            rnic_cm_nic_counters(controlled, &nic) == RNIC_CM_OK
                && nic.rx_pause_ctrl_phy == 0,
            "disabled PFC keeps rx_pause_ctrl_phy at zero");

        rnic_cm_profile pfc_prof = cx5;
        std::memset(pfc_prof.name, 0, sizeof(pfc_prof.name));
        std::memcpy(pfc_prof.name, "cx5_100g_pfc_test", 17);
        std::memset(pfc_prof.derived_from, 0, sizeof(pfc_prof.derived_from));
        std::memcpy(pfc_prof.derived_from, "cx5_100g", 8);
        pfc_prof.pfc_enabled = 1;
        rnic_cm_device* pfc_dev = rnic_cm_create(&pfc_prof, &cc_cfg);
        test.check(pfc_dev != nullptr, "pfc_enabled caller profile constructs");
        if (pfc_dev != nullptr) {
            rnic_cm_nic_counter_set pfc_nic{};
            test.check(
                rnic_cm_event(pfc_dev, &pfc_ev, 2000) == RNIC_CM_OK
                    && rnic_cm_nic_counters(pfc_dev, &pfc_nic) == RNIC_CM_OK
                    && pfc_nic.rx_pause_ctrl_phy == 1,
                "PFC_PAUSED increments rx_pause_ctrl_phy through RnicDevice::nicCounters");
            rnic_cm_event_info resume_ev{};
            resume_ev.kind = RNIC_CM_EVENT_PFC_RESUMED;
            test.check(
                rnic_cm_event(pfc_dev, &resume_ev, 2500) == RNIC_CM_OK,
                "PFC_RESUMED clears active pause on pfc_enabled profile");
            rnic_cm_destroy(pfc_dev);
        }

        rnic_cm_packet cnp_pkt;
        std::memset(&cnp_pkt, 0, sizeof(cnp_pkt));
        cnp_pkt.qpn = 11;
        cnp_pkt.kind = RNIC_CM_PACKET_CNP;
        rnic_cm_rx_result rx_res;
        test.check(
            rnic_cm_rx_packet(controlled, &cnp_pkt, 3000, &rx_res) == RNIC_CM_OK
                && rx_res.outcome == RNIC_CM_RX_DELIVERED,
            "wire CNP packet reaches the reaction gate through rnic_cm_rx_packet");
        test.check(
            rnic_cm_nic_counters(controlled, &nic) == RNIC_CM_OK
                && nic.rp_cnp_handled == 1
                && nic.rp_current_rate_bps < 20000000000ULL,
            "wire CNP packet cuts the reaction gate rate");
        rnic_cm_destroy(controlled);
    }

    // Shared per-NIC transmit pacer arbitrates across multiple QPs and rejects
    // static queue_pairs_per_port double-division.
    rnic_cm_nic_pacer* pacer = rnic_cm_nic_pacer_create(&cx5);
    test.check(pacer != nullptr, "shared NIC pacer constructs from cx5_100g");
    if (pacer != nullptr) {
        rnic_cm_config bad_share = cc_cfg;
        bad_share.congestion_control = 0;
        bad_share.receive = 0;
        bad_share.queue_pairs_per_port = 4;
        test.check(
            rnic_cm_create_on_nic(&cx5, &bad_share, pacer) == nullptr,
            "shared NIC pacer rejects static queue_pairs_per_port > 1");

        rnic_cm_config qp0_cfg = cc_cfg;
        qp0_cfg.qpn = 21;
        qp0_cfg.policy_context_token = 21;
        qp0_cfg.receive = 0;
        qp0_cfg.congestion_control = 0;
        rnic_cm_config qp1_cfg = qp0_cfg;
        qp1_cfg.qpn = 22;
        qp1_cfg.policy_context_token = 22;
        rnic_cm_device* qp0 = rnic_cm_create_on_nic(&cx5, &qp0_cfg, pacer);
        rnic_cm_device* qp1 = rnic_cm_create_on_nic(&cx5, &qp1_cfg, pacer);
        test.check(
            qp0 != nullptr && qp1 != nullptr,
            "two QPs attach to one shared NIC pacer");
        if (qp0 != nullptr && qp1 != nullptr) {
            rnic_cm_wqe wqe;
            std::memset(&wqe, 0, sizeof(wqe));
            wqe.wr_id = 1;
            wqe.destination = 2;
            wqe.payload_bytes = 4096;
            wqe.sge_count = 1;
            wqe.signaled = 1;
            std::uint64_t id0 = 0;
            std::uint64_t id1 = 0;
            rnic_cm_doorbell_batch db;
            rnic_cm_post(qp0, &wqe, 0, &id0);
            rnic_cm_post(qp1, &wqe, 0, &id1);
            rnic_cm_doorbell(qp0, 0, &db);
            rnic_cm_doorbell(qp1, 0, &db);

            // Step in reverse order (qp1 before qp0) at t = 2,340,000 ps:
            // round-robin cursor starts at qp0, so qp0 still wins 2,340,000 ps
            // and qp1 gets the next NIC slot at 2,677,466 ps with 0 late releases.
            std::uint64_t ch = 0;
            rnic_cm_progress(qp1, 2340000ULL, &ch);
            rnic_cm_progress(qp0, 2340000ULL, &ch);
            rnic_cm_packet p0{};
            rnic_cm_packet p1{};
            std::size_t c0 = 0;
            std::size_t c1 = 0;
            rnic_cm_tx_next(qp0, &p0, 1, &c0);
            rnic_cm_tx_next(qp1, &p1, 1, &c1);
            test.check(
                c0 == 1 && c1 == 0 && p0.issued_at_ps == 2340000ULL,
                "round-robin NIC arbiter grants QP 0 first even when QP 1 is stepped first");
            std::uint64_t next1 = 0;
            test.check(
                rnic_cm_next_event_ps(qp1, &next1) == RNIC_CM_OK
                    && next1 == 2677466ULL,
                "QP 1 announces the exact next NIC wire slot");
            rnic_cm_progress(qp0, next1, &ch);
            rnic_cm_progress(qp1, next1, &ch);
            rnic_cm_tx_next(qp1, &p1, 1, &c1);
            rnic_cm_counter_set cnt0{};
            rnic_cm_counter_set cnt1{};
            rnic_cm_counters(qp0, &cnt0);
            rnic_cm_counters(qp1, &cnt1);
            test.check(
                c1 == 1 && p1.issued_at_ps == 2677466ULL
                    && cnt0.tx_late_releases == 0
                    && cnt1.tx_late_releases == 0,
                "QP 1 issues on the second NIC slot with zero late releases");

            rnic_cm_nic_pacer_counters pc{};
            test.check(
                rnic_cm_nic_pacer_read_counters(pacer, &pc) == RNIC_CM_OK
                    && pc.attached_qps == 2
                    && pc.packets_arbitrated == 2
                    && pc.messages_arbitrated == 2
                    && pc.arbiter_stalls >= 1,
                "NIC pacer counters track attached QPs, grants, and arbiter stalls");
        }
        rnic_cm_destroy(qp1);
        rnic_cm_destroy(qp0);
        rnic_cm_nic_pacer_counters after_destroy{};
        test.check(
            rnic_cm_nic_pacer_read_counters(pacer, &after_destroy) == RNIC_CM_OK
                && after_destroy.attached_qps == 0,
            "destroying attached QPs detaches them cleanly from the NIC pacer");
        rnic_cm_nic_pacer_destroy(pacer);
    }
}

void testFacadeExtensions(TestRunner& test) {
    rnic_cm_profile cx5{};
    test.check(
        rnic_cm_profile_preset("cx5_100g", &cx5) == RNIC_CM_OK
            && cx5.exact_wire_headers == 0,
        "cx5_100g preset defaults exact_wire_headers to 0");
    test.check(
        rnic_cm_counter_count() == 74u
            && std::string(rnic_cm_counter_name(25u)) == "tx_inflight_packets"
            && std::string(rnic_cm_counter_name(73u)) == "rp_alpha_updates"
            && std::string(rnic_cm_counter_name(74u)).empty(),
        "C facade exports 74 named counters including tx_inflight_packets and reaction state");

    // BACK-63: per-scenario packet window limit and dynamic reconfiguration.
    rnic_cm_config pkt_cfg{};
    pkt_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    pkt_cfg.qpn = 31;
    pkt_cfg.policy_context_token = 31;
    pkt_cfg.sq_depth = 8;
    pkt_cfg.cq_depth = 16;
    pkt_cfg.packetization = 1;
    pkt_cfg.max_inflight_wqes = 4;
    pkt_cfg.max_inflight_bytes = 65536;
    pkt_cfg.max_inflight_packets = 3;
    rnic_cm_device* win_dev = rnic_cm_create(&cx5, &pkt_cfg);
    test.check(win_dev != nullptr, "packet-window endpoint constructs");
    if (win_dev != nullptr) {
        for (std::uint64_t i = 1; i <= 2; ++i) {
            rnic_cm_wqe wqe{};
            wqe.wr_id = i;
            wqe.destination = 2;
            wqe.payload_bytes = 16384;
            wqe.sge_count = 1;
            wqe.signaled = 1;
            std::uint64_t id = 0;
            test.check(
                rnic_cm_post(win_dev, &wqe, 0, &id) == RNIC_CM_OK,
                "post 16 KiB WQE into packet-window endpoint");
        }
        rnic_cm_doorbell_batch db{};
        rnic_cm_doorbell(win_dev, 0, &db);
        std::vector<rnic_cm_packet> issued;
        for (int guard = 0; guard < 32; ++guard) {
            std::uint64_t next_ps = 0;
            if (rnic_cm_next_event_ps(win_dev, &next_ps) != RNIC_CM_OK) {
                break;
            }
            std::uint64_t ch = 0;
            rnic_cm_progress(win_dev, next_ps, &ch);
            rnic_cm_packet batch[8]{};
            std::size_t cnt = 0;
            rnic_cm_tx_next(win_dev, batch, 8, &cnt);
            for (std::size_t k = 0; k < cnt; ++k) {
                issued.push_back(batch[k]);
            }
        }
        rnic_cm_counter_set cset{};
        std::uint64_t named_inflight = 0;
        test.check(
            issued.size() == 3
                && rnic_cm_counters(win_dev, &cset) == RNIC_CM_OK
                && cset.tx_inflight_packets == 3
                && cset.tx_inflight_bytes == 12288
                && cset.tx_inflight_wqes == 1
                && rnic_cm_counter(
                       win_dev, "tx_inflight_packets", &named_inflight)
                    == RNIC_CM_OK
                && named_inflight == 3,
            "max_inflight_packets=3 caps outstanding packets at 3");
        test.check(
            rnic_cm_set_inflight_limits(win_dev, 4, 65536, 4)
                == RNIC_CM_ERROR_STATE,
            "set_inflight_limits refuses reconfiguration while work is active");
        rnic_cm_destroy(win_dev);
    }

    // BACK-65: exact RoCEv2 headers and ANOM-02 2 x 512 B RC SEND split.
    rnic_cm_profile exact_cx5 = cx5;
    exact_cx5.exact_wire_headers = 1;
    rnic_cm_config ex_cfg{};
    ex_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    ex_cfg.qpn = 32;
    ex_cfg.policy_context_token = 32;
    ex_cfg.sq_depth = 16;
    ex_cfg.cq_depth = 32;
    ex_cfg.packetization = 1;
    rnic_cm_device* ex_dev = rnic_cm_create(&exact_cx5, &ex_cfg);
    test.check(ex_dev != nullptr, "exact_wire_headers endpoint constructs");
    if (ex_dev != nullptr) {
        rnic_cm_wqe bad_ud{};
        bad_ud.wr_id = 99;
        bad_ud.destination = 2;
        bad_ud.payload_bytes = 4097;
        bad_ud.sge_count = 1;
        bad_ud.opcode = RNIC_CM_OPCODE_UD_SEND;
        std::uint64_t bad_id = 0;
        test.check(
            rnic_cm_post(ex_dev, &bad_ud, 0, &bad_id) == RNIC_CM_ERROR_ARGUMENT,
            "UD SEND above operating MTU fails closed");

        rnic_cm_wqe write_wqe{};
        write_wqe.wr_id = 1;
        write_wqe.destination = 2;
        write_wqe.payload_bytes = 16384;
        write_wqe.sge_count = 1;
        write_wqe.opcode = RNIC_CM_OPCODE_RDMA_WRITE;
        write_wqe.signaled = 1;

        rnic_cm_wqe anom_wqe{};
        anom_wqe.wr_id = 2;
        anom_wqe.destination = 2;
        anom_wqe.payload_bytes = 1024;
        anom_wqe.sge_count = 2;
        anom_wqe.opcode = RNIC_CM_OPCODE_SEND;
        anom_wqe.signaled = 1;

        std::uint64_t id1 = 0;
        std::uint64_t id2 = 0;
        rnic_cm_post(ex_dev, &write_wqe, 0, &id1);
        rnic_cm_post(ex_dev, &anom_wqe, 0, &id2);
        rnic_cm_doorbell_batch db{};
        rnic_cm_doorbell(ex_dev, 0, &db);

        std::vector<rnic_cm_packet> pkts;
        for (int guard = 0; guard < 32; ++guard) {
            std::uint64_t next_ps = 0;
            if (rnic_cm_next_event_ps(ex_dev, &next_ps) != RNIC_CM_OK) {
                break;
            }
            std::uint64_t ch = 0;
            rnic_cm_progress(ex_dev, next_ps, &ch);
            rnic_cm_packet batch[8]{};
            std::size_t cnt = 0;
            rnic_cm_tx_next(ex_dev, batch, 8, &cnt);
            for (std::size_t k = 0; k < cnt; ++k) {
                pkts.push_back(batch[k]);
            }
        }
        test.check(
            pkts.size() == 6
                && pkts[0].wire_bytes == 4174
                && pkts[1].wire_bytes == 4158
                && pkts[2].wire_bytes == 4158
                && pkts[3].wire_bytes == 4158
                && pkts[4].payload_bytes == 512
                && pkts[4].payload_offset_bytes == 0
                && pkts[4].wire_bytes == 574
                && pkts[5].payload_bytes == 512
                && pkts[5].payload_offset_bytes == 512
                && pkts[5].wire_bytes == 574,
            "REF-5 16 KiB WRITE (16648 B) and REF-10 ANOM-02 2-SGE SEND (2x574=1148 B) match exact framing");
        rnic_cm_destroy(ex_dev);
    }

    // BACK-67: read-only host-memory access ledger and MttMpt/QpcIcm accounting.
    rnic_cm_config hm_cfg_ep{};
    hm_cfg_ep.version = SIMLLM_RNIC_CM_ABI_VERSION;
    hm_cfg_ep.qpn = 33;
    hm_cfg_ep.policy_context_token = 33;
    hm_cfg_ep.sq_depth = 8;
    hm_cfg_ep.cq_depth = 16;
    hm_cfg_ep.packetization = 1;
    rnic_cm_host_memory_config hm_cfg{};
    hm_cfg.version = SIMLLM_RNIC_CM_HOST_MEMORY_VERSION;
    hm_cfg.mkey = 77;
    hm_cfg.data_allocation_id = 16;
    hm_cfg.page_size_bytes = 4096;
    hm_cfg.page_count = 2;
    rnic_cm_device* hm_dev =
        rnic_cm_create_with_host_memory(&cx5, &hm_cfg_ep, &hm_cfg);
    test.check(hm_dev != nullptr, "host-memory endpoint constructs");
    if (hm_dev != nullptr) {
        rnic_cm_wqe wqe{};
        wqe.wr_id = 1;
        wqe.destination = 2;
        wqe.payload_bytes = 64;
        wqe.sge_count = 1;
        wqe.signaled = 1;
        std::uint64_t wid = 0;
        test.check(
            rnic_cm_post_data_region(hm_dev, &wqe, 16, 77, 4096, 0, &wid)
                == RNIC_CM_OK,
            "post_data_region accepts valid page-1 offset");
        rnic_cm_doorbell_batch db{};
        rnic_cm_doorbell(hm_dev, 0, &db);

        std::map<std::uint64_t, std::vector<std::uint64_t>> wire_due;
        std::uint64_t now_ps = 0;
        std::size_t ccnt = 0;
        rnic_cm_cqe cqe{};
        for (int guard = 0; guard < 128 && ccnt == 0; ++guard) {
            while (!wire_due.empty() && wire_due.begin()->first <= now_ps) {
                const std::uint64_t due = wire_due.begin()->first;
                for (std::uint64_t tok : wire_due.begin()->second) {
                    rnic_cm_event_info ev{};
                    ev.token = tok;
                    ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                    rnic_cm_event(hm_dev, &ev, due);
                    ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                    rnic_cm_event(hm_dev, &ev, due);
                    ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                    rnic_cm_event(hm_dev, &ev, due);
                }
                wire_due.erase(wire_due.begin());
            }
            std::uint64_t ch = 0;
            rnic_cm_progress(hm_dev, now_ps, &ch);
            rnic_cm_packet pkt{};
            std::size_t pcnt = 0;
            while (rnic_cm_tx_next(hm_dev, &pkt, 1, &pcnt) == RNIC_CM_OK
                   && pcnt == 1) {
                wire_due[pkt.issued_at_ps + 10000ULL].push_back(pkt.token);
            }
            rnic_cm_poll(hm_dev, &cqe, 1, now_ps, &ccnt);
            if (ccnt > 0) {
                break;
            }
            std::uint64_t best = std::numeric_limits<std::uint64_t>::max();
            std::uint64_t next_ps = 0;
            if (rnic_cm_next_event_ps(hm_dev, &next_ps) == RNIC_CM_OK) {
                best = next_ps;
            }
            if (!wire_due.empty()) {
                best = std::min(best, wire_due.begin()->first);
            }
            if (best == std::numeric_limits<std::uint64_t>::max()) {
                break;
            }
            now_ps = std::max(now_ps, best);
        }

        std::uint64_t rec_count = 0;
        rnic_cm_memory_access_record r0{}, r1{}, r2{}, r3{};
        rnic_cm_metadata_accounting_set meta{};
        test.check(
            ccnt == 1
                && rnic_cm_memory_access_count(hm_dev, &rec_count) == RNIC_CM_OK
                && rec_count == 4
                && rnic_cm_memory_access_at(hm_dev, 0, &r0) == RNIC_CM_OK
                && rnic_cm_memory_access_at(hm_dev, 1, &r1) == RNIC_CM_OK
                && rnic_cm_memory_access_at(hm_dev, 2, &r2) == RNIC_CM_OK
                && rnic_cm_memory_access_at(hm_dev, 3, &r3) == RNIC_CM_OK
                && r0.object_kind == RNIC_CM_MEM_OBJ_SQ_RING
                && r1.object_kind == RNIC_CM_MEM_OBJ_QPC_ICM
                && r1.stage_count == 0
                && r2.object_kind == RNIC_CM_MEM_OBJ_DATA_REGION
                && r2.allocation_id == 16
                && r2.mkey == 77
                && r2.page_index == 1
                && r2.stage_count == 3
                && r2.stage_0 == RNIC_CM_MEM_STAGE_MKEY
                && r2.stage_1 == RNIC_CM_MEM_STAGE_MPT
                && r2.stage_2 == RNIC_CM_MEM_STAGE_MTT
                && r2.translation_tx_count == 2
                && r3.object_kind == RNIC_CM_MEM_OBJ_CQ_RING
                && rnic_cm_metadata_accounting(hm_dev, &meta) == RNIC_CM_OK
                && meta.mtt_mpt_transactions == 4
                && meta.mtt_mpt_useful_bytes == 88
                && meta.qpc_icm_transactions == 1
                && meta.qpc_icm_useful_bytes == 256,
            "host-memory ledger and MttMpt/QpcIcm accounting match exact stage sequence");
        rnic_cm_destroy(hm_dev);
    }
}

void testLossBurstRxRefinementsAndStagedDcqcn(TestRunner& test) {
    rnic_cm_profile cx5{};
    test.check(
        rnic_cm_profile_preset("cx5_100g", &cx5) == RNIC_CM_OK,
        "load cx5_100g preset for BACK-62/64/66 tests");

    // BACK-64: Receive refinements (write-only counter, ACK MSN, coalescing, RQ/RNR).
    rnic_cm_config rx_cfg{};
    rx_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    rx_cfg.qpn = 61;
    rx_cfg.policy_context_token = 1;
    rx_cfg.sq_depth = 8;
    rx_cfg.cq_depth = 16;
    rx_cfg.packetization = 1;
    rx_cfg.receive = 1;
    rx_cfg.receive_refinements = static_cast<std::uint8_t>(
        RNIC_CM_RX_REFINE_WRITE_ONLY_COUNTER | RNIC_CM_RX_REFINE_ACK_MSN
        | RNIC_CM_RX_REFINE_RQ_RNR);
    rnic_cm_device* rdev = rnic_cm_create(&cx5, &rx_cfg);
    test.check(rdev != nullptr, "receive-refined endpoint constructs");
    if (rdev != nullptr) {
        test.check(
            rnic_cm_post_recv(rdev, 61u, 1u) == RNIC_CM_OK,
            "post 1 RQ credit succeeds");
        rnic_cm_packet p0{};
        p0.kind = RNIC_CM_PACKET_DATA;
        p0.service = RNIC_CM_SERVICE_RC;
        p0.qpn = 61;
        p0.destination = 2;
        p0.psn = 0;
        p0.payload_bytes = 256;
        p0.wire_bytes = 320;
        p0.last_of_message = 1;
        rnic_cm_rx_result res0{};
        test.check(
            rnic_cm_rx_packet_opcode(
                rdev, &p0, RNIC_CM_OPCODE_RDMA_WRITE, 0, &res0)
                == RNIC_CM_OK
                && res0.outcome == RNIC_CM_RX_DELIVERED
                && res0.reply_msn == 1,
            "RDMA_WRITE consumes 0 RQ credits and advances reply_msn to 1");
        p0.psn = 1;
        rnic_cm_rx_result res1{};
        test.check(
            rnic_cm_rx_packet_opcode(
                rdev, &p0, RNIC_CM_OPCODE_SEND, 500000, &res1)
                == RNIC_CM_OK
                && res1.outcome == RNIC_CM_RX_DELIVERED
                && res1.reply_msn == 2,
            "first SEND consumes the posted RQ credit and advances reply_msn to 2");
        p0.psn = 2;
        rnic_cm_rx_result res2{};
        test.check(
            rnic_cm_rx_packet_opcode(
                rdev, &p0, RNIC_CM_OPCODE_SEND, 1000000, &res2)
                == RNIC_CM_OK
                && res2.outcome == RNIC_CM_RX_DISCARDED_RNR
                && res2.reply_kind == RNIC_CM_PACKET_RNR_NAK
                && res2.reply_psn == 2
                && res2.reply_msn == 2,
            "exhausted RQ emits RNR NAK without advancing PSN or MSN");
        rnic_cm_nic_counter_set nic{};
        rnic_cm_nic_counters(rdev, &nic);
        test.check(
            nic.rx_write_requests == 1 && nic.out_of_sequence == 0,
            "rx_write_requests counts only RDMA_WRITE and RNR leaves out_of_sequence 0");
        rnic_cm_destroy(rdev);
    }

    // BACK-62 & BACK-66: Loss-burst counting and staged dual-gated DCQCN counters.
    rnic_cm_profile sprof = cx5;
    sprof.dcqcn_alpha_init_ppm = 1000000ULL;
    sprof.dcqcn_alpha_gain_ppm = 1000000ULL;
    sprof.dcqcn_rate_increase_interval_ps = 1000000000ULL;
    sprof.dcqcn_byte_reset = 4160ULL;
    sprof.dcqcn_rate_increase_step_bps = 1000000000ULL;
    sprof.dcqcn_rate_step_bps = 2000000000ULL;
    sprof.dcqcn_rate_reduce_ps = 0ULL;
    rnic_cm_config scfg{};
    scfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    scfg.qpn = 62;
    scfg.policy_context_token = 1;
    scfg.sq_depth = 8;
    scfg.cq_depth = 16;
    scfg.packetization = 1;
    scfg.receive = 1;
    scfg.congestion_control = 1;
    scfg.staged_dcqcn = 1;
    rnic_cm_device* sdev = rnic_cm_create(&sprof, &scfg);
    test.check(sdev != nullptr, "staged DCQCN endpoint constructs");
    if (sdev != nullptr) {
        rnic_cm_event_info rate_ev{};
        rate_ev.kind = RNIC_CM_EVENT_RATE_UPDATED;
        rate_ev.token = 80000000000ULL;
        rnic_cm_event(sdev, &rate_ev, 0);
        rnic_cm_event_info cnp{};
        cnp.kind = RNIC_CM_EVENT_CNP_RECEIVED;
        rnic_cm_event(sdev, &cnp, 0);
        std::uint64_t rt = 0;
        std::uint64_t rc_bps = 0;
        std::uint64_t sr = 0;
        std::uint64_t srt = 0;
        rnic_cm_counter(sdev, "rp_target_rate_bps", &rt);
        rnic_cm_counter(sdev, "rp_current_rate_bps", &rc_bps);
        rnic_cm_counter(sdev, "roce_slow_restart", &sr);
        rnic_cm_counter(sdev, "roce_slow_restart_trans", &srt);
        test.check(
            rt == 80000000000ULL && rc_bps == 40000000000ULL && sr == 1
                && srt == 1,
            "staged DCQCN captures target rate and increments slow-restart counters");
        rnic_cm_destroy(sdev);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string projection_path;
        std::string design_path;
        std::string scratch_dir;
        if (argc == 2
            && std::string(argv[1]) == "--render-anomaly-table") {
            std::cout << simllm::rnic::renderRnicAnomalyTableMarkdown();
            return 0;
        }
        if (argc >= 2) {
            projection_path = argv[1];
        }
        if (argc >= 3) {
            design_path = argv[2];
        }
        if (argc >= 4) {
            scratch_dir = argv[3];
        }
        if (argc > 4) {
            std::cerr
                << "usage: simllm_rnic_cmodel_test "
                   "[projection.md [design.md [scratch-dir]]]\n";
            return 2;
        }
        TestRunner test;
        testProfile(test);
        testAnomalyTable(test, projection_path, design_path);
        testTxPipeline(test);
        testFacade(test, scratch_dir);
        testIngressMeter(test);
        testReceiveProcessor(test);
        testRequesterTransport(test);
        testReceiveFacade(test);
        testControlFacadeAndNicPacer(test);
        testFacadeExtensions(test);
        testLossBurstRxRefinementsAndStagedDcqcn(test);
        if (test.failures() != 0) {
            std::cerr << test.failures() << " golden-model checks failed\n";
            return 1;
        }
        std::cout << "RNIC golden-model checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "unexpected golden-model failure: " << error.what()
                  << '\n';
        return 1;
    }
}
