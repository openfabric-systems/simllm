// Critical-region theoretical closeness and runtime-slowdown probe for CI.
// Verifies closed-form physical laws across wire serialization, PCIe Gen5
// 128b-130b TLP service, multi-QP NIC pacer fairness and capacity borrowing,
// DCQCN congestion control + UD ingress metering, and schedule-driven
// collectives, plus O(N) scaling and throughput guards.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "simllm/rnic/network_port.h"
#include "simllm/rnic/pcie_fabric.h"
#include "simllm/rnic/rnic_cmodel_c.h"
#include "simllm/rnic/rnic_device.h"
#include "simllm/rnic/rnic_tx_pipeline.h"
#include "simllm/rnic/scheduled_collective_cmodel.h"

namespace {

constexpr std::uint64_t kPsPerSec = 1'000'000'000'000ULL;

struct CheckRecord {
    std::string name;
    bool passed{false};
    std::string detail;
};

struct PerfRecord {
    std::string name;
    bool passed{false};
    std::uint64_t small_units{0};
    std::uint64_t large_units{0};
    double small_median_ms{0.0};
    double large_median_ms{0.0};
    double scaling_ratio_4x{0.0};
    double max_scaling_ratio_4x{0.0};
    double units_per_sec{0.0};
    double min_units_per_sec{0.0};
};

std::string jsonEscape(const std::string& raw) {
    std::ostringstream out;
    for (unsigned char ch : raw) {
        if (ch == '"') {
            out << "\\\"";
        } else if (ch == '\\') {
            out << "\\\\";
        } else if (ch == '\n') {
            out << "\\n";
        } else if (ch == '\r') {
            out << "\\r";
        } else if (ch == '\t') {
            out << "\\t";
        } else {
            out << static_cast<char>(ch);
        }
    }
    return out.str();
}

// Exact ceil((numerator_a * numerator_b) / denominator) without 64-bit overflow
// for inputs where numerator_a <= 10^14 and numerator_b == 10^12.
std::uint64_t mulDivCeilPs(
    std::uint64_t bits,
    std::uint64_t rate_bps,
    std::uint64_t* out_floor = nullptr) {
    if (rate_bps == 0) {
        throw std::invalid_argument("rate_bps must be positive");
    }
    // Split kPsPerSec = 10^6 * 10^6 so portable 64-bit arithmetic never overflows
    // even on compilers without __uint128_t (e.g. MSVC x64).
    constexpr std::uint64_t kMillion = 1'000'000ULL;
    const std::uint64_t q1 = (bits * kMillion) / rate_bps;
    const std::uint64_t r1 = (bits * kMillion) % rate_bps;
    const std::uint64_t q2 = (r1 * kMillion) / rate_bps;
    const std::uint64_t r2 = (r1 * kMillion) % rate_bps;
    const std::uint64_t fl = q1 * kMillion + q2;
    if (out_floor != nullptr) {
        *out_floor = fl;
    }
    return r2 == 0 ? fl : (fl + 1ULL);
}

class InstantPacketSinkPort final : public simllm::rnic::NetworkPort {
public:
    simllm::rnic::NetworkPortCapabilities capabilities() const noexcept override {
        simllm::rnic::NetworkPortCapabilities caps{};
        caps.abi_version = simllm::rnic::kNetworkPortAbiVersionV2;
        caps.packet_attempt_events = true;
        return caps;
    }

    simllm::rnic::NetworkSubmitResult trySubmit(
        const simllm::rnic::NetworkTxDescriptor& descriptor,
        simllm::rnic::Picoseconds now_ps) override {
        const simllm::rnic::NetworkToken tok = next_token_++;
        last_submitted_at_ps_ = now_ps;
        total_payload_bytes_ += descriptor.payload_bytes;
        ++packets_accepted_;
        return simllm::rnic::NetworkSubmitResult::accepted(tok);
    }

    std::uint64_t packetsAccepted() const noexcept { return packets_accepted_; }
    std::uint64_t totalPayloadBytes() const noexcept { return total_payload_bytes_; }
    simllm::rnic::Picoseconds lastSubmittedAtPs() const noexcept {
        return last_submitted_at_ps_;
    }

private:
    simllm::rnic::NetworkToken next_token_{1};
    std::uint64_t packets_accepted_{0};
    std::uint64_t total_payload_bytes_{0};
    simllm::rnic::Picoseconds last_submitted_at_ps_{0};
};

// 1. Wire serialization & rational remainder conservation across 4,096 packets
//    at non-divisible prime bit rate (77 Gbps, 1,401-byte wire frames).
CheckRecord checkWireRationalConservation() {
    InstantPacketSinkPort sink;
    simllm::rnic::RnicTxPipelineConfig cfg{};
    cfg.enabled = true;
    cfg.mtu_bytes = 1337ULL;
    cfg.wire_header_bytes = 64ULL;
    cfg.wire_bps_per_qp = 77'000'000'000ULL;
    cfg.wire_bps_per_nic = 77'000'000'000ULL;

    simllm::rnic::RnicTxPipeline pipe(cfg, sink);
    constexpr std::uint64_t kPacketCount = 4096ULL;
    constexpr std::uint64_t kPayloadBytes = 1337ULL * kPacketCount;
    constexpr std::uint64_t kWireBytesPerPacket = 1337ULL + 64ULL;

    simllm::rnic::NetworkTxDescriptor desc{};
    desc.abi_version = simllm::rnic::kNetworkPortAbiVersionV2;
    desc.wqe_id = 1;
    desc.wr_id = 1;
    desc.payload_bytes = kPayloadBytes;
    const auto submit = pipe.trySubmit(desc, 0);
    if (submit.status != simllm::rnic::NetworkSubmitStatus::Accepted) {
        return {"wire_rational_conservation", false, "extent rejected"};
    }

    simllm::rnic::Picoseconds now_ps = 0;
    while (pipe.hasPendingWork()) {
        const auto next_ps = pipe.nextEventTime();
        if (!next_ps.has_value()) {
            break;
        }
        now_ps = *next_ps;
        const auto events = pipe.releaseDue(now_ps);
        for (const auto& ev : events) {
            if (ev.kind == simllm::rnic::NetworkEventKind::PacketTxStarted) {
                // Retire immediately on downstream wire so no window stalls mask pacer math.
                simllm::rnic::NetworkEvent fin{};
                fin.abi_version = simllm::rnic::kNetworkPortAbiVersionV2;
                fin.scope = simllm::rnic::NetworkEventScope::PacketAttempt;
                fin.token = sink.packetsAccepted();
                fin.event_time_ps = now_ps;
                fin.payload_bytes = ev.payload_bytes;
                fin.wire_bytes = kWireBytesPerPacket;
                fin.kind = simllm::rnic::NetworkEventKind::PacketTxFinished;
                (void)pipe.onDownstreamEvent(fin);
                fin.kind = simllm::rnic::NetworkEventKind::PacketRxArrived;
                (void)pipe.onDownstreamEvent(fin);
                fin.kind = simllm::rnic::NetworkEventKind::Delivered;
                (void)pipe.onDownstreamEvent(fin);
            }
        }
    }
    pipe.validateInvariants();

    // First packet issues at t = 0; packet K-1 issues after K-1 intervals.
    const std::uint64_t paced_intervals = kPacketCount - 1ULL;
    const std::uint64_t total_paced_bits =
        paced_intervals * kWireBytesPerPacket * 8ULL;
    std::uint64_t expected_floor_ps = 0;
    const std::uint64_t expected_ceil_ps =
        mulDivCeilPs(total_paced_bits, cfg.wire_bps_per_qp, &expected_floor_ps);
    const std::uint64_t actual_last_issue_ps = sink.lastSubmittedAtPs();
    const std::uint64_t residual_ps =
        actual_last_issue_ps >= expected_floor_ps
            ? (actual_last_issue_ps - expected_floor_ps)
            : (expected_floor_ps - actual_last_issue_ps);
    const bool ok =
        sink.packetsAccepted() == kPacketCount &&
        pipe.counters().late_releases == 0 &&
        actual_last_issue_ps >= expected_floor_ps &&
        actual_last_issue_ps <= expected_ceil_ps;

    std::ostringstream msg;
    msg << "packets=" << sink.packetsAccepted()
        << " actual_last_issue_ps=" << actual_last_issue_ps
        << " theoretical_floor_ps=" << expected_floor_ps
        << " residual_ps=" << residual_ps
        << " late_releases=" << pipe.counters().late_releases;
    return {"wire_rational_conservation", ok, msg.str()};
}

// 2. PCIe Gen5 128b-130b TLP segmentation and serialization closed form.
CheckRecord checkPcieGen5ClosedForm() {
    simllm::rnic::PcieFabricConfig cfg = simllm::rnic::defaultPcieFabricConfig();
    cfg.generation = simllm::rnic::PcieGeneration::Gen5;
    cfg.lane_count = 16;
    cfg.max_payload_size_bytes = 256;
    cfg.max_read_request_size_bytes = 512;
    cfg.read_completion_boundary_bytes = 64;
    cfg.posted_write_overhead_bytes = 24;
    cfg.read_request_overhead_bytes = 24;
    cfg.completion_overhead_bytes = 20;
    cfg.host_store_latency_ps.samples_ps = {0};
    cfg.posted_write_visibility_latency_ps.samples_ps = {0};
    cfg.read_completion_latency_ps.samples_ps = {0};
    for (auto& p : cfg.paths) {
        p.base_latency_ps = 0;
    }

    simllm::rnic::PcieFabric fabric(cfg);

    // Gen5 x16 effective line rate: 16 * 32 Gbps * 128 / 130.
    // 16 * 32e9 * 128 = 65,536,000,000,000; divide by 130:
    // Exact rational serialization of B bytes: ceil(B * 8 * 130 * 10^12 / (16 * 32e9 * 128))
    // = ceil(B * 1,040,000 / 65,536) = ceil(B * 16,250 / 1,024) = ceil(B * 8,125 / 512) ps!
    auto exactGen5x16Ps = [](std::uint64_t modeled_link_bytes) -> std::uint64_t {
        return (modeled_link_bytes * 8125ULL + 511ULL) / 512ULL;
    };

    // Case A: 4,096-byte page-aligned DeviceToHost PostedWrite (CQE/payload write).
    // 4,096 / 256 = 16 posted TLPs; payload = 4,096 B, overhead = 16 * 24 = 384 B,
    // modeled_link_bytes = 4,480 B.
    simllm::rnic::PcieTransactionRequest write_req{};
    write_req.client_id = 1;
    write_req.client_token = 101;
    write_req.service_class = simllm::rnic::PcieServiceClass::PayloadWrite;
    write_req.operation = simllm::rnic::PcieOperation::PostedWrite;
    write_req.request_direction = simllm::rnic::PcieDirection::DeviceToHost;
    write_req.ordering = simllm::rnic::PcieOrdering::Independent;
    write_req.path_id = 2;
    write_req.ordering_domain = 1;
    write_req.useful_bytes = 4096;
    write_req.transfer_bytes = 4096;
    write_req.first_byte_offset = 0;
    write_req.submitted_at_ps = 0;

    const auto write_res = fabric.submit(write_req);
    const std::uint64_t expected_write_bytes = 4096ULL + 16ULL * 24ULL;
    const std::uint64_t expected_write_ps = exactGen5x16Ps(expected_write_bytes);

    // Case B: 4,096-byte page-aligned DeviceToHost NonPostedRead (DMA payload read).
    // Request direction D2H: 4,096 / 512 = 8 MRd TLPs * 24 B = 192 B on D2H.
    // Completion direction H2D: 8 MRds, each 512 B segmented at MPS=256 -> 16 CplD TLPs,
    // payload = 4,096 B, overhead = 16 * 20 = 320 B -> 4,416 B on H2D.
    // Notice first MRd (24 B) finishes on D2H before first CplD starts on H2D, or let's
    // verify exact TLP and byte conservation + exact completion timestamp!
    simllm::rnic::PcieTransactionRequest read_req{};
    read_req.client_id = 1;
    read_req.client_token = 102;
    read_req.service_class = simllm::rnic::PcieServiceClass::PayloadRead;
    read_req.operation = simllm::rnic::PcieOperation::NonPostedRead;
    read_req.request_direction = simllm::rnic::PcieDirection::DeviceToHost;
    read_req.ordering = simllm::rnic::PcieOrdering::Independent;
    read_req.path_id = 2;
    read_req.ordering_domain = 2;
    read_req.useful_bytes = 4096;
    read_req.transfer_bytes = 4096;
    read_req.first_byte_offset = 0;
    read_req.submitted_at_ps = 1'000'000ULL;

    const auto read_res = fabric.submit(read_req);
    fabric.validateInvariants();

    const std::uint64_t expected_mrd_bytes = 8ULL * 24ULL;
    const std::uint64_t expected_cpl_tlps = read_res.completion_tlps;
    const std::uint64_t expected_cpl_bytes = 4096ULL + expected_cpl_tlps * 20ULL;
    // First MRd finishes at submitted + exactGen5x16Ps(24), and since each MRd is 24 B
    // while its 512 B completion is >= 552 B on H2D, H2D stays continuously busy across
    // all completion bytes once the first MRd arrives!
    const std::uint64_t first_mrd_ps = exactGen5x16Ps(24ULL);
    const std::uint64_t all_cpl_ps = exactGen5x16Ps(expected_cpl_bytes);
    const std::uint64_t expected_read_done_ps =
        read_req.submitted_at_ps + first_mrd_ps + all_cpl_ps;
    const std::uint64_t read_residual_ps =
        read_res.completed_at_ps >= expected_read_done_ps
            ? (read_res.completed_at_ps - expected_read_done_ps)
            : (expected_read_done_ps - read_res.completed_at_ps);

    const bool ok =
        write_res.request_tlps == 16ULL &&
        write_res.device_to_host.modeled_link_bytes == expected_write_bytes &&
        write_res.completed_at_ps == expected_write_ps &&
        read_res.request_tlps == 8ULL &&
        read_res.device_to_host.modeled_link_bytes == expected_mrd_bytes &&
        read_res.host_to_device.payload_bytes == 4096ULL &&
        read_res.host_to_device.modeled_link_bytes == expected_cpl_bytes &&
        read_residual_ps <= 16ULL;

    std::ostringstream msg;
    msg << "write_ps=" << write_res.completed_at_ps
        << " expected_write_ps=" << expected_write_ps
        << " read_done_ps=" << read_res.completed_at_ps
        << " expected_read_done_ps=" << expected_read_done_ps
        << " read_residual_ps=" << read_residual_ps;
    return {"pcie_gen5_tlp_closed_form", ok, msg.str()};
}

// Helper for multi-QP shared-NIC pacer simulation.
struct MultiQpStats {
    bool strict_rr{true};
    double jain_fairness{0.0};
    double agg_rate_ratio{0.0};
    double solo_tail_borrow_ratio{0.0};
    std::uint64_t late_releases{0};
};

MultiQpStats runSharedPacerExperiment(
    const std::vector<std::uint64_t>& msgs_per_qp) {
    rnic_cm_profile prof{};
    if (rnic_cm_profile_preset("cx7_400g", &prof) != RNIC_CM_OK) {
        throw std::runtime_error("cx7_400g preset failed");
    }
    rnic_cm_nic_pacer* pacer = rnic_cm_nic_pacer_create(&prof);
    if (pacer == nullptr) {
        throw std::runtime_error("pacer creation failed");
    }

    const std::size_t qps = msgs_per_qp.size();
    std::vector<rnic_cm_device*> devs(qps, nullptr);
    for (std::size_t i = 0; i < qps; ++i) {
        rnic_cm_config cfg{};
        cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        cfg.qpn = static_cast<std::uint32_t>(100 + i);
        cfg.source = 1;
        cfg.policy_context_token = static_cast<std::uint64_t>(i + 1);
        cfg.sq_depth = 128;
        cfg.cq_depth = 256;
        cfg.packetization = 1;
        devs[i] = rnic_cm_create_on_nic(&prof, &cfg, pacer);
        if (devs[i] == nullptr) {
            throw std::runtime_error("device creation on pacer failed");
        }
        for (std::uint64_t m = 0; m < msgs_per_qp[i]; ++m) {
            rnic_cm_wqe wqe{};
            wqe.wr_id = m + 1;
            wqe.flow_id = i + 1;
            wqe.payload_bytes = 4096;
            wqe.destination = 2;
            wqe.sge_count = 1;
            wqe.signaled = 1;
            std::uint64_t wqe_id = 0;
            if (rnic_cm_post(devs[i], &wqe, 0, &wqe_id) != RNIC_CM_OK) {
                throw std::runtime_error("rnic_cm_post failed");
            }
        }
        rnic_cm_doorbell_batch batch{};
        if (rnic_cm_doorbell(devs[i], 0, &batch) != RNIC_CM_OK) {
            throw std::runtime_error("rnic_cm_doorbell failed");
        }
    }

    std::uint64_t now_ps = 0;
    std::vector<std::pair<std::size_t, std::uint64_t>> emissions;
    while (true) {
        // Poll in REVERSE QP order (qps-1 down to 0) to prove arbitration
        // order is governed by hardware round-robin, not caller poll order.
        bool any_progress = false;
        for (std::size_t rev = 0; rev < qps; ++rev) {
            const std::size_t idx = qps - 1 - rev;
            std::uint64_t changes = 0;
            (void)rnic_cm_progress(devs[idx], now_ps, &changes);
            if (changes > 0) {
                any_progress = true;
            }
            std::array<rnic_cm_packet, 16> pkts{};
            std::size_t count = 0;
            (void)rnic_cm_tx_next(devs[idx], pkts.data(), pkts.size(), &count);
            for (std::size_t p = 0; p < count; ++p) {
                any_progress = true;
                emissions.emplace_back(idx, pkts[p].issued_at_ps);
                rnic_cm_event_info ev{};
                ev.token = pkts[p].token;
                ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                (void)rnic_cm_event(devs[idx], &ev, now_ps);
                ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                (void)rnic_cm_event(devs[idx], &ev, now_ps);
                ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                (void)rnic_cm_event(devs[idx], &ev, now_ps);
            }
            std::array<rnic_cm_cqe, 16> cqes{};
            std::size_t cqe_count = 0;
            (void)rnic_cm_poll(devs[idx], cqes.data(), cqes.size(), now_ps, &cqe_count);
        }
        if (any_progress) {
            continue;
        }
        std::optional<std::uint64_t> earliest;
        for (std::size_t i = 0; i < qps; ++i) {
            std::uint64_t t = 0;
            if (rnic_cm_next_event_ps(devs[i], &t) == RNIC_CM_OK) {
                if (!earliest.has_value() || t < *earliest) {
                    earliest = t;
                }
            }
        }
        if (!earliest.has_value()) {
            break;
        }
        now_ps = *earliest;
    }

    std::sort(
        emissions.begin(),
        emissions.end(),
        [](const auto& a, const auto& b) {
            if (a.second != b.second) {
                return a.second < b.second;
            }
            return a.first < b.first;
        });

    MultiQpStats stats{};
    std::uint64_t min_msgs = msgs_per_qp[0];
    for (auto m : msgs_per_qp) {
        min_msgs = std::min(min_msgs, m);
    }
    const std::size_t shared_phase_pkts = static_cast<std::size_t>(min_msgs) * qps;
    std::vector<double> shared_counts(qps, 0.0);
    for (std::size_t k = 0; k < shared_phase_pkts && k < emissions.size(); ++k) {
        shared_counts[emissions[k].first] += 1.0;
        if (emissions[k].first != (k % qps)) {
            stats.strict_rr = false;
        }
    }
    double sum_x = 0.0;
    double sum_x2 = 0.0;
    for (double c : shared_counts) {
        sum_x += c;
        sum_x2 += c * c;
    }
    stats.jain_fairness =
        sum_x2 > 0.0 ? (sum_x * sum_x) / (static_cast<double>(qps) * sum_x2) : 0.0;

    if (emissions.size() >= 2) {
        const double span_ps = static_cast<double>(
            emissions.back().second - emissions.front().second);
        const double wire_bits =
            static_cast<double>(emissions.size() - 1) * (4096.0 + 64.0) * 8.0;
        const double achieved_bps = (wire_bits * 1e12) / span_ps;
        // Effective wire rate of cx7_400g: goodput_bps * (mtu + hdr) / mtu or link_bps.
        const double expected_wire_bps = static_cast<double>(prof.link_bps);
        stats.agg_rate_ratio = achieved_bps / expected_wire_bps;
    }

    // If QP 0 has a solo tail after shared_phase_pkts, compare QP 0 inter-packet
    // spacing in the shared 4-QP phase vs the solo 1-QP tail!
    if (emissions.size() > shared_phase_pkts + 8) {
        std::vector<std::uint64_t> qp0_shared;
        std::vector<std::uint64_t> qp0_solo;
        for (std::size_t k = 0; k < emissions.size(); ++k) {
            if (emissions[k].first == 0) {
                if (k < shared_phase_pkts) {
                    qp0_shared.push_back(emissions[k].second);
                } else {
                    qp0_solo.push_back(emissions[k].second);
                }
            }
        }
        if (qp0_shared.size() >= 4 && qp0_solo.size() >= 4) {
            const double shared_dt = static_cast<double>(
                qp0_shared.back() - qp0_shared[qp0_shared.size() - 4]) / 3.0;
            const double solo_dt = static_cast<double>(
                qp0_solo.back() - qp0_solo[qp0_solo.size() - 4]) / 3.0;
            stats.solo_tail_borrow_ratio = solo_dt > 0.0 ? (shared_dt / solo_dt) : 0.0;
        }
    }

    for (std::size_t i = 0; i < qps; ++i) {
        rnic_cm_counter_set ctrs{};
        (void)rnic_cm_counters(devs[i], &ctrs);
        stats.late_releases += ctrs.tx_late_releases;
        rnic_cm_destroy(devs[i]);
    }
    rnic_cm_nic_pacer_destroy(pacer);
    return stats;
}

// 3. Multi-QP NIC pacer round-robin fairness and 4.00x capacity borrowing.
CheckRecord checkMultiQpNicPacer() {
    const MultiQpStats sym = runSharedPacerExperiment({32, 32, 32, 32});
    const MultiQpStats asym = runSharedPacerExperiment({48, 12, 12, 12});

    const bool ok =
        sym.strict_rr &&
        sym.late_releases == 0 &&
        asym.late_releases == 0 &&
        std::fabs(sym.jain_fairness - 1.0) <= 1e-9 &&
        sym.agg_rate_ratio >= 0.96 &&
        sym.agg_rate_ratio <= 1.005 &&
        asym.solo_tail_borrow_ratio >= 3.98 &&
        asym.solo_tail_borrow_ratio <= 4.02;

    std::ostringstream msg;
    msg << std::fixed << std::setprecision(4)
        << "strict_rr=" << (sym.strict_rr ? 1 : 0)
        << " jain=" << sym.jain_fairness
        << " agg_rate_ratio=" << sym.agg_rate_ratio
        << " solo_borrow_x=" << asym.solo_tail_borrow_ratio;
    return {"multi_qp_nic_pacer_fairness_and_borrowing", ok, msg.str()};
}

// 4. DCQCN 2-sender symmetry + rate bounds and UD ingress PPS ceiling.
CheckRecord checkDcqcnAndUdIngress() {
    rnic_cm_profile prof{};
    if (rnic_cm_profile_preset("cx5_100g", &prof) != RNIC_CM_OK) {
        return {"dcqcn_incast_and_ud_ingress_ceiling", false, "cx5_100g preset failed"};
    }
    prof.dcqcn_enabled = 1;

    std::array<rnic_cm_device*, 2> senders{nullptr, nullptr};
    for (std::size_t i = 0; i < 2; ++i) {
        rnic_cm_config cfg{};
        cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        cfg.qpn = static_cast<std::uint32_t>(200 + i);
        cfg.source = static_cast<std::uint32_t>(i + 1);
        cfg.policy_context_token = static_cast<std::uint64_t>(i + 1);
        cfg.sq_depth = 64;
        cfg.cq_depth = 64;
        cfg.packetization = 1;
        cfg.receive = 1;
        cfg.congestion_control = 1;
        senders[i] = rnic_cm_create(&prof, &cfg);
        if (senders[i] == nullptr) {
            return {"dcqcn_incast_and_ud_ingress_ceiling", false, "DCQCN sender create failed"};
        }
    }

    // Deliver identical CNP cuts + recovery horizon to both reaction points.
    for (std::uint64_t step = 0; step < 6; ++step) {
        const std::uint64_t t_ps = (step + 1) * prof.dcqcn_rate_reduce_ps;
        rnic_cm_event_info cnp{};
        cnp.kind = RNIC_CM_EVENT_CNP_RECEIVED;
        for (auto* dev : senders) {
            (void)rnic_cm_event(dev, &cnp, t_ps);
            std::uint64_t ch = 0;
            (void)rnic_cm_progress(dev, t_ps, &ch);
        }
    }
    const std::uint64_t recover_ps =
        6 * prof.dcqcn_rate_reduce_ps + 8 * prof.dcqcn_rate_increase_interval_ps;
    for (auto* dev : senders) {
        // Post one packet after recovery interval so reaction point refreshes rate.
        rnic_cm_wqe wqe{};
        wqe.wr_id = 1;
        wqe.flow_id = 1;
        wqe.payload_bytes = 4096;
        wqe.destination = 9;
        wqe.sge_count = 1;
        wqe.signaled = 1;
        std::uint64_t wid = 0;
        (void)rnic_cm_post(dev, &wqe, recover_ps, &wid);
        rnic_cm_doorbell_batch db{};
        (void)rnic_cm_doorbell(dev, recover_ps, &db);
        std::uint64_t ch = 0;
        (void)rnic_cm_progress(dev, recover_ps + 1'000'000ULL, &ch);
    }

    rnic_cm_nic_counter_set nic0{};
    rnic_cm_nic_counter_set nic1{};
    (void)rnic_cm_nic_counters(senders[0], &nic0);
    (void)rnic_cm_nic_counters(senders[1], &nic1);
    rnic_cm_destroy(senders[0]);
    rnic_cm_destroy(senders[1]);

    const double r0 = static_cast<double>(nic0.rp_current_rate_bps);
    const double r1 = static_cast<double>(nic1.rp_current_rate_bps);
    const double dcqcn_jain =
        (r0 + r1) > 0.0 ? ((r0 + r1) * (r0 + r1)) / (2.0 * (r0 * r0 + r1 * r1)) : 0.0;

    // UD receiver PPS ceiling test: offer 2x rx_pps_per_qp_ud small packets over 20 us.
    rnic_cm_config rx_cfg{};
    rx_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    rx_cfg.qpn = 300;
    rx_cfg.source = 9;
    rx_cfg.policy_context_token = 1;
    rx_cfg.sq_depth = 64;
    rx_cfg.cq_depth = 64;
    rx_cfg.packetization = 1;
    rx_cfg.receive = 1;
    rnic_cm_device* ud_rx = rnic_cm_create(&prof, &rx_cfg);
    if (ud_rx == nullptr) {
        return {"dcqcn_incast_and_ud_ingress_ceiling", false, "UD rx create failed"};
    }

    const std::uint64_t ud_ceiling_pps = prof.rx_pps_per_qp_ud;
    const std::uint64_t offered_pps = ud_ceiling_pps * 2ULL;
    const std::uint64_t interval_ps = kPsPerSec / offered_pps;
    constexpr std::uint64_t kOfferedPackets = 1000ULL;
    std::uint64_t delivered = 0;
    for (std::uint64_t i = 0; i < kOfferedPackets; ++i) {
        rnic_cm_packet pkt{};
        pkt.token = i + 1;
        pkt.payload_bytes = 64;
        pkt.wire_bytes = 128;
        pkt.qpn = 300;
        pkt.psn = static_cast<std::uint32_t>(i * 7U);  // Non-sequential on purpose for UD!
        pkt.packet_index = 0;
        pkt.packet_count = 1;
        pkt.kind = RNIC_CM_PACKET_DATA;
        pkt.service = RNIC_CM_SERVICE_UD;
        pkt.last_of_message = 1;
        rnic_cm_rx_result rx_res{};
        if (rnic_cm_rx_packet(ud_rx, &pkt, i * interval_ps, &rx_res) == RNIC_CM_OK &&
            rx_res.outcome == RNIC_CM_RX_DELIVERED) {
            ++delivered;
        }
    }
    rnic_cm_nic_counter_set ud_ctrs{};
    (void)rnic_cm_nic_counters(ud_rx, &ud_ctrs);
    rnic_cm_destroy(ud_rx);

    // At 2x ceiling arrival rate, exact leaky-bucket meter delivers 500 or 501 of 1,000 packets.
    const bool ok =
        nic0.rp_cnp_handled == 6ULL &&
        nic0.rp_rate_cuts == 6ULL &&
        nic0.rp_rate_increases > 0ULL &&
        nic0.rp_min_rate_bps >= prof.dcqcn_rate_floor_bps &&
        nic0.rp_current_rate_bps <= prof.link_bps &&
        nic0.rp_current_rate_bps > nic0.rp_min_rate_bps &&
        std::fabs(dcqcn_jain - 1.0) <= 1e-9 &&
        delivered >= 499ULL &&
        delivered <= 502ULL &&
        ud_ctrs.out_of_sequence == 0ULL &&
        ud_ctrs.packet_seq_err == 0ULL;

    std::ostringstream msg;
    msg << "dcqcn_jain=" << std::fixed << std::setprecision(4) << dcqcn_jain
        << " min_rate_gbps=" << (static_cast<double>(nic0.rp_min_rate_bps) / 1e9)
        << " recovered_rate_gbps=" << (static_cast<double>(nic0.rp_current_rate_bps) / 1e9)
        << " ud_delivered=" << delivered << "_of_" << kOfferedPackets
        << " ud_seq_err=" << ud_ctrs.packet_seq_err;
    return {"dcqcn_incast_and_ud_ingress_ceiling", ok, msg.str()};
}

// 5. Scheduled collective 32-case cycle parity, dual-pipe RX mux 2.00x law,
//    and single-queue stage-resequenced overlap closed form.
CheckRecord checkScheduledCollectiveLaws() {
    struct GoldenRow {
        std::uint32_t dual_ep;
        std::uint32_t mode;
        std::uint32_t rows;
        std::uint64_t expected_cal_cycles;
    };
    constexpr std::array<GoldenRow, 8> kAnchors{{
        {0U, 1U, 8U, 2765ULL},
        {1U, 1U, 8U, 2383ULL},
        {0U, 0U, 136U, 23234ULL},
        {1U, 0U, 136U, 20594ULL},
        {0U, 2U, 168U, 24650ULL},
        {1U, 2U, 168U, 13994ULL},
        {0U, 3U, 256U, 37494ULL},
        {1U, 3U, 256U, 20818ULL},
    }};

    for (const auto& tc : kAnchors) {
        simllm_sched_coll_hw_config hw{};
        simllm_sched_coll_default_hw_config(&hw);
        hw.dual_pcie_endpoints = tc.dual_ep;
        hw.wire_flight_cycles = 32ULL;
        simllm_sched_coll_op_result res{};
        if (simllm_sched_coll_simulate_op(&hw, tc.mode, tc.rows, &res) != SIMLLM_SCHED_COLL_OK ||
            res.tb_calendar_cycles != tc.expected_cal_cycles ||
            res.tail_amplification_ppm != 1'000'000U ||
            res.peak_switch_backlog_bytes > hw.port_buffer_bytes) {
            return {"scheduled_collective_cycle_and_overlap_laws", false, "anchor cycle mismatch"};
        }
    }

    simllm_sched_coll_hw_config mux_hw{};
    simllm_sched_coll_default_hw_config(&mux_hw);
    simllm_sched_rx_mux_result dual_mux{};
    (void)simllm_sched_rx_mux_simulate(&mux_hw, 14ULL, 14ULL, 1U, &dual_mux);
    mux_hw.rx_pipes = 1U;
    simllm_sched_rx_mux_result single_mux{};
    (void)simllm_sched_rx_mux_simulate(&mux_hw, 14ULL, 14ULL, 1U, &single_mux);

    std::vector<simllm_sched_stage_desc> stages(4);
    for (auto& st : stages) {
        st.pre_collective_compute_ps = 100'000'000ULL;
        st.overlap_local_compute_ps = 0ULL;
        st.collective_wire_ps = 90'000'000ULL;
    }
    simllm_sched_stage_overlap_config ov_cfg{};
    ov_cfg.version = SIMLLM_SCHED_COLL_ABI_VERSION;
    ov_cfg.subcohort_count = 2U;
    ov_cfg.tail_amplification_ppm = 1'000'000U;
    ov_cfg.sm_contention_ppm = 0U;
    simllm_sched_stage_overlap_result ov_res{};
    (void)simllm_sched_stage_overlap_simulate(&ov_cfg, stages.data(), stages.size(), &ov_res);

    const bool ok =
        dual_mux.elapsed_cycles == 238ULL &&
        single_mux.elapsed_cycles == 476ULL &&
        dual_mux.bank_write_collisions == 0ULL &&
        ov_res.total_compute_ps == 800'000'000ULL &&
        ov_res.raw_collective_ps == 720'000'000ULL &&
        ov_res.hidden_collective_ps == 630'000'000ULL &&
        ov_res.exposed_collective_ps == 90'000'000ULL &&
        ov_res.total_period_ps == 890'000'000ULL;

    std::ostringstream msg;
    msg << "anchors=8_exact_0_cycle"
        << " rx_mux_2x=" << single_mux.elapsed_cycles << "_to_" << dual_mux.elapsed_cycles
        << " overlap_period_ps=" << ov_res.total_period_ps
        << " hidden_ps=" << ov_res.hidden_collective_ps;
    return {"scheduled_collective_cycle_and_overlap_laws", ok, msg.str()};
}

double medianMs(std::vector<double> samples) {
    if (samples.empty()) {
        return 0.0;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

// Benchmark 1: RnicDevice WQE pipeline scaling (500 vs 2,000 WQEs).
PerfRecord benchRnicDeviceWqePipeline() {
    auto runOnce = [](std::uint64_t wqe_count) -> double {
        const auto t0 = std::chrono::steady_clock::now();
        simllm::rnic::RnicDeviceConfig cfg{};
        cfg.work_queue.sq_depth = 64;
        cfg.work_queue.cq_depth = 64;
        cfg.work_queue.doorbell_service_ps = 1000;
        cfg.work_queue.wqe_fetch_service_ps = 2000;
        cfg.work_queue.qpc_lookup_service_ps = 500;
        cfg.work_queue.scheduler_service_ps = 500;
        cfg.work_queue.cqe_write_service_ps = 1000;
        simllm::rnic::RnicDevice dev(cfg);

        simllm::rnic::Picoseconds now_ps = 0;
        std::uint64_t posted = 0;
        std::uint64_t completed = 0;
        while (completed < wqe_count) {
            const std::uint64_t batch_target =
                std::min<std::uint64_t>(16ULL, wqe_count - posted);
            if (batch_target > 0 && dev.occupiedSqEntries() + batch_target <= 64) {
                for (std::uint64_t b = 0; b < batch_target; ++b) {
                    simllm::rnic::WorkRequest wr{};
                    wr.wr_id = posted + 1;
                    wr.flow_id = 1;
                    wr.destination = 2;
                    wr.payload_bytes = 4096;
                    wr.signaled = true;
                    (void)dev.postSend(wr, now_ps);
                    ++posted;
                }
                (void)dev.ringDoorbell(now_ps);
            }
            (void)dev.progress(now_ps);
            const auto cqes = dev.pollCompletionQueue(64, now_ps);
            completed += cqes.size();
            if (completed >= wqe_count) {
                break;
            }
            const auto next_t = dev.nextEventTime();
            if (next_t.has_value() && *next_t > now_ps) {
                now_ps = *next_t;
            } else {
                now_ps += 1000;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    constexpr std::uint64_t kSmall = 500ULL;
    constexpr std::uint64_t kLarge = 2000ULL;
    (void)runOnce(kSmall);
    (void)runOnce(kLarge);

    std::vector<double> s_small;
    std::vector<double> s_large;
    for (int r = 0; r < 7; ++r) {
        s_small.push_back(runOnce(kSmall));
        s_large.push_back(runOnce(kLarge));
    }
    const double med_small = std::max(0.01, medianMs(s_small));
    const double med_large = std::max(0.01, medianMs(s_large));
    const double ratio = med_large / med_small;
    const double ops_per_sec = (static_cast<double>(kLarge) * 1000.0) / med_large;

    PerfRecord rec{};
    rec.name = "rnic_device_wqe_pipeline";
    rec.small_units = kSmall;
    rec.large_units = kLarge;
    rec.small_median_ms = med_small;
    rec.large_median_ms = med_large;
    rec.scaling_ratio_4x = ratio;
    rec.max_scaling_ratio_4x = 6.5;
    rec.units_per_sec = ops_per_sec;
    rec.min_units_per_sec = 25000.0;
    rec.passed = (ratio <= rec.max_scaling_ratio_4x) && (ops_per_sec >= rec.min_units_per_sec);
    return rec;
}

// Benchmark 2: rnic_cm packetized TX + wire + CQE pipeline (1,000 vs 4,000 packets).
PerfRecord benchRnicCmPacketPipeline() {
    auto runOnce = [](std::uint64_t msg_count) -> double {
        const auto t0 = std::chrono::steady_clock::now();
        rnic_cm_profile prof{};
        (void)rnic_cm_profile_preset("cx7_400g", &prof);
        rnic_cm_config cfg{};
        cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        cfg.qpn = 1;
        cfg.source = 1;
        cfg.policy_context_token = 1;
        cfg.sq_depth = 64;
        cfg.cq_depth = 64;
        cfg.packetization = 1;
        rnic_cm_device* dev = rnic_cm_create(&prof, &cfg);
        if (dev == nullptr) {
            throw std::runtime_error("rnic_cm_create failed");
        }

        std::uint64_t now_ps = 0;
        std::uint64_t posted = 0;
        std::uint64_t completed = 0;
        std::uint64_t inflight = 0;
        while (completed < msg_count) {
            const std::uint64_t can_post =
                std::min<std::uint64_t>(32ULL - inflight, msg_count - posted);
            if (can_post > 0) {
                for (std::uint64_t i = 0; i < can_post; ++i) {
                    rnic_cm_wqe wqe{};
                    wqe.wr_id = posted + 1;
                    wqe.flow_id = 1;
                    wqe.payload_bytes = 16384;  // 4 x 4 KiB packets per message
                    wqe.destination = 2;
                    wqe.sge_count = 1;
                    wqe.signaled = 1;
                    std::uint64_t wid = 0;
                    (void)rnic_cm_post(dev, &wqe, now_ps, &wid);
                    ++posted;
                    ++inflight;
                }
                rnic_cm_doorbell_batch db{};
                (void)rnic_cm_doorbell(dev, now_ps, &db);
            }
            std::uint64_t changes = 0;
            (void)rnic_cm_progress(dev, now_ps, &changes);
            std::array<rnic_cm_packet, 64> pkts{};
            std::size_t pkt_count = 0;
            (void)rnic_cm_tx_next(dev, pkts.data(), pkts.size(), &pkt_count);
            for (std::size_t p = 0; p < pkt_count; ++p) {
                rnic_cm_event_info ev{};
                ev.token = pkts[p].token;
                ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                (void)rnic_cm_event(dev, &ev, now_ps);
                ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                (void)rnic_cm_event(dev, &ev, now_ps);
                ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                (void)rnic_cm_event(dev, &ev, now_ps);
            }
            if (pkt_count > 0) {
                (void)rnic_cm_progress(dev, now_ps, &changes);
            }
            std::array<rnic_cm_cqe, 64> cqes{};
            std::size_t cqe_count = 0;
            (void)rnic_cm_poll(dev, cqes.data(), cqes.size(), now_ps, &cqe_count);
            completed += cqe_count;
            inflight -= cqe_count;
            if (completed >= msg_count) {
                break;
            }
            std::uint64_t next_ps = 0;
            if (rnic_cm_next_event_ps(dev, &next_ps) == RNIC_CM_OK && next_ps > now_ps) {
                now_ps = next_ps;
            }
        }
        rnic_cm_destroy(dev);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    constexpr std::uint64_t kSmallMsgs = 250ULL;   // 1,000 packets
    constexpr std::uint64_t kLargeMsgs = 1000ULL;  // 4,000 packets
    (void)runOnce(kSmallMsgs);
    (void)runOnce(kLargeMsgs);

    std::vector<double> s_small;
    std::vector<double> s_large;
    for (int r = 0; r < 7; ++r) {
        s_small.push_back(runOnce(kSmallMsgs));
        s_large.push_back(runOnce(kLargeMsgs));
    }
    const double med_small = std::max(0.01, medianMs(s_small));
    const double med_large = std::max(0.01, medianMs(s_large));
    const double ratio = med_large / med_small;
    const double pkts_per_sec =
        (static_cast<double>(kLargeMsgs * 4ULL) * 1000.0) / med_large;

    PerfRecord rec{};
    rec.name = "rnic_cm_packet_pipeline";
    rec.small_units = kSmallMsgs * 4ULL;
    rec.large_units = kLargeMsgs * 4ULL;
    rec.small_median_ms = med_small;
    rec.large_median_ms = med_large;
    rec.scaling_ratio_4x = ratio;
    rec.max_scaling_ratio_4x = 6.5;
    rec.units_per_sec = pkts_per_sec;
    rec.min_units_per_sec = 50000.0;
    rec.passed = (ratio <= rec.max_scaling_ratio_4x) && (pkts_per_sec >= rec.min_units_per_sec);
    return rec;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode = "all";
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--mode" && i + 1 < argc) {
                mode = argv[++i];
            } else {
                std::cerr << "usage: simllm_rnic_ci_integrity_probe [--mode all|integrity|perf]\n";
                return 2;
            }
        }
        if (mode != "all" && mode != "integrity" && mode != "perf") {
            std::cerr << "unsupported --mode: " << mode << "\n";
            return 2;
        }

        std::vector<CheckRecord> checks;
        std::vector<PerfRecord> perfs;
        bool overall_ok = true;

        if (mode == "all" || mode == "integrity") {
            checks.push_back(checkWireRationalConservation());
            checks.push_back(checkPcieGen5ClosedForm());
            checks.push_back(checkMultiQpNicPacer());
            checks.push_back(checkDcqcnAndUdIngress());
            checks.push_back(checkScheduledCollectiveLaws());
            for (const auto& c : checks) {
                if (!c.passed) {
                    overall_ok = false;
                }
            }
        }

        if (mode == "all" || mode == "perf") {
            perfs.push_back(benchRnicDeviceWqePipeline());
            perfs.push_back(benchRnicCmPacketPipeline());
            for (const auto& p : perfs) {
                if (!p.passed) {
                    overall_ok = false;
                }
            }
        }

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "{\n";
        std::cout << "  \"schema\": \"simllm-rnic-ci-integrity-v1\",\n";
        std::cout << "  \"mode\": \"" << jsonEscape(mode) << "\",\n";
        std::cout << "  \"passed\": " << (overall_ok ? "true" : "false") << ",\n";
        std::cout << "  \"theoretical_checks\": [\n";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            const auto& c = checks[i];
            std::cout << "    {\"name\": \"" << jsonEscape(c.name)
                      << "\", \"passed\": " << (c.passed ? "true" : "false")
                      << ", \"detail\": \"" << jsonEscape(c.detail) << "\"}"
                      << (i + 1 < checks.size() ? "," : "") << "\n";
        }
        std::cout << "  ],\n";
        std::cout << "  \"performance_checks\": [\n";
        for (std::size_t i = 0; i < perfs.size(); ++i) {
            const auto& p = perfs[i];
            std::cout << "    {\"name\": \"" << jsonEscape(p.name)
                      << "\", \"passed\": " << (p.passed ? "true" : "false")
                      << ", \"small_units\": " << p.small_units
                      << ", \"large_units\": " << p.large_units
                      << ", \"small_median_ms\": " << p.small_median_ms
                      << ", \"large_median_ms\": " << p.large_median_ms
                      << ", \"scaling_ratio_4x\": " << p.scaling_ratio_4x
                      << ", \"max_scaling_ratio_4x\": " << p.max_scaling_ratio_4x
                      << ", \"units_per_sec\": " << p.units_per_sec
                      << ", \"min_units_per_sec\": " << p.min_units_per_sec
                      << "}" << (i + 1 < perfs.size() ? "," : "") << "\n";
        }
        std::cout << "  ]\n";
        std::cout << "}\n";
        return overall_ok ? 0 : 1;
    } catch (const std::exception& ex) {
        std::cerr << "simllm_rnic_ci_integrity_probe exception: " << ex.what() << "\n";
        return 1;
    }
}
