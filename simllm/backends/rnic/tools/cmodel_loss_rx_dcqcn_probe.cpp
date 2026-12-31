// Native validation probe for BACK-62, BACK-64, and BACK-66
// (`examples/rnic_cmodel_loss_rx_dcqcn_v1`).
//
// Exercises requester loss-burst `packet_seq_err` counting (BACK-62),
// opt-in responder RTL refinements (`rx_write_requests` opcode filtering,
// 24-bit AETH `reply_msn`, bounded in-place ACK coalescing with timer flush,
// and responder RQ credit / RNR NAK semantics) plus design-doc external-event
// token rules (BACK-64), and the 5 reaction-point internal state counters plus
// dual-gated 5-stage DCQCN recovery across C and IEEE 1800-2017 DPI-C
// (BACK-66).

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "simllm/rnic/rnic_anomaly_table.h"
#include "simllm/rnic/rnic_cmodel_c.h"
#include "simllm/rnic/rnic_cmodel_dpi.h"
#include "simllm/rnic/rnic_hw_profile.h"

namespace fs = std::filesystem;

namespace {

constexpr std::uint64_t kPsPerSec = 1000000000000ULL;
constexpr std::uint64_t kPsPerMs = 1000000000ULL;
constexpr std::uint64_t kCnpWireBytes = 64ULL;

struct GlobalHealthTracker {
    bool zero_late_releases{true};
    bool zero_cnp_ignored{true};
    bool inert_counters_zero{true};
    bool monotone_counters{true};
    std::uint64_t endpoints_checked{0};

    void checkSnapshot(
        const rnic_cm_counter_set& dev,
        const rnic_cm_nic_counter_set& nic,
        const rnic_cm_nic_counter_set* prev_nic = nullptr) {
        if (dev.tx_late_releases != 0) {
            zero_late_releases = false;
        }
        if (nic.rp_cnp_ignored != 0) {
            zero_cnp_ignored = false;
        }
        if (nic.np_ecn_marked_roce_packets != 0
            || nic.rx_out_of_buffer != 0
            || nic.outbound_pci_stalled_rd != 0
            || nic.outbound_pci_stalled_wr != 0) {
            inert_counters_zero = false;
        }
        if (prev_nic != nullptr) {
            if (nic.packet_seq_err < prev_nic->packet_seq_err
                || nic.roce_adp_retrans < prev_nic->roce_adp_retrans
                || nic.rp_cnp_handled < prev_nic->rp_cnp_handled
                || nic.out_of_sequence < prev_nic->out_of_sequence
                || nic.duplicate_request < prev_nic->duplicate_request
                || nic.rx_discards_phy < prev_nic->rx_discards_phy
                || nic.np_cnp_sent < prev_nic->np_cnp_sent
                || nic.rx_write_requests < prev_nic->rx_write_requests
                || nic.rx_packets_phy < prev_nic->rx_packets_phy
                || nic.tx_packets_phy < prev_nic->tx_packets_phy
                || nic.roce_slow_restart < prev_nic->roce_slow_restart
                || nic.roce_slow_restart_trans
                    < prev_nic->roce_slow_restart_trans
                || nic.rp_alpha_updates < prev_nic->rp_alpha_updates) {
                monotone_counters = false;
            }
        }
        ++endpoints_checked;
    }

    void checkDevice(rnic_cm_device* dev) {
        rnic_cm_counter_set c{};
        rnic_cm_nic_counter_set n{};
        if (rnic_cm_counters(dev, &c) != RNIC_CM_OK
            || rnic_cm_nic_counters(dev, &n) != RNIC_CM_OK) {
            throw std::runtime_error("counter query failed in health tracker");
        }
        checkSnapshot(c, n, nullptr);
    }

    void checkDpi(void* handle) {
        rnic_dpi_counter_set dc{};
        rnic_dpi_nic_counter_set dn{};
        if (rnic_dpi_counters(handle, &dc) != RNIC_CM_OK
            || rnic_dpi_nic_counters(handle, &dn) != RNIC_CM_OK) {
            throw std::runtime_error("DPI counter query failed in health tracker");
        }
        rnic_cm_counter_set c{};
        rnic_cm_nic_counter_set n{};
        std::memcpy(&c, &dc, sizeof(c));
        std::memcpy(&n, &dn, sizeof(n));
        checkSnapshot(c, n, nullptr);
    }

    bool allHealthy() const noexcept {
        return zero_late_releases && zero_cnp_ignored && inert_counters_zero
            && monotone_counters && endpoints_checked > 0;
    }
};

std::string readTextFile(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("failed to open file: " + path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// G6: Verify design doc carries the complete 11-event token table and
// preserves the 19-row anomaly table projection verbatim.
bool verifyDesignDocContract(const fs::path& repo_root) {
    const fs::path design_doc = repo_root / "docs" / "design" / "rnic-cmodel.md";
    const fs::path anomaly_doc =
        repo_root / "docs" / "design" / "rnic-anomaly-table.md";
    const std::string text = readTextFile(design_doc);
    const std::string expected_proj =
        simllm::rnic::renderRnicAnomalyTableMarkdown();
    const std::string actual_proj_file = readTextFile(anomaly_doc);
    if (actual_proj_file != expected_proj) {
        return false;
    }
    if (text.find("### External events and token rules") == std::string::npos) {
        return false;
    }
    const std::array<const char*, 11> kEvents = {
        "RNIC_CM_EVENT_EXTENT_DELIVERED",
        "RNIC_CM_EVENT_EXTENT_DROPPED",
        "RNIC_CM_EVENT_PACKET_TX_FINISHED",
        "RNIC_CM_EVENT_PACKET_RX_ARRIVED",
        "RNIC_CM_EVENT_PACKET_DELIVERED",
        "RNIC_CM_EVENT_PACKET_DROPPED",
        "RNIC_CM_EVENT_ECN_MARKED",
        "RNIC_CM_EVENT_CNP_RECEIVED",
        "RNIC_CM_EVENT_PFC_PAUSED",
        "RNIC_CM_EVENT_PFC_RESUMED",
        "RNIC_CM_EVENT_RATE_UPDATED",
    };
    for (const char* ev_name : kEvents) {
        if (text.find(ev_name) == std::string::npos) {
            return false;
        }
    }
    for (std::size_t i = 0; i < simllm::rnic::kRnicAnomalyRowCount; ++i) {
        const std::string rendered =
            simllm::rnic::renderRnicAnomalyRow(simllm::rnic::kRnicAnomalyTable[i]);
        if (text.find(rendered) == std::string::npos) {
            return false;
        }
    }
    return true;
}

// E1: Loss-burst two-burst and span-rollover exact oracle.
struct E1Result {
    std::uint64_t two_burst_lost_packets{0};
    std::uint64_t two_burst_packet_seq_err{0};
    std::uint64_t two_burst_recovery_episodes{0};
    std::uint64_t span_rollover_packet_seq_err{0};
};

struct CoupledRunStats {
    std::uint64_t lost_packets{0};
    std::uint64_t packet_seq_err{0};
    std::uint64_t recovery_episodes{0};
    std::uint64_t completions{0};
};

// Coupled 1-requester + 1-responder RC loop with deterministic drop schedule
// `shouldDrop(psn, transmission_attempt)`.
template <typename DropFn>
CoupledRunStats runCoupledLossScenario(
    std::uint64_t total_messages,
    std::uint64_t payload_bytes_per_msg,
    DropFn&& should_drop,
    GlobalHealthTracker& health) {
    rnic_cm_profile prof{};
    if (rnic_cm_profile_preset("cx5_100g", &prof) != RNIC_CM_OK) {
        throw std::runtime_error("cx5_100g preset failed");
    }
    // High drain so only explicit scheduled drops occur.
    prof.rx_drain_bps = 200000000000ULL;
    prof.np_cnp_threshold_bytes = prof.rx_ingress_bytes;

    rnic_cm_config req_cfg{};
    req_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    req_cfg.qpn = 11;
    req_cfg.source = 2;
    req_cfg.policy_context_token = 1;
    req_cfg.sq_depth = 1024;
    req_cfg.cq_depth = 2048;
    req_cfg.packetization = 1;
    req_cfg.receive = 1;
    req_cfg.congestion_control = 1;

    rnic_cm_config rsp_cfg = req_cfg;
    rsp_cfg.qpn = 11;
    rsp_cfg.source = 1;

    rnic_cm_device* req = rnic_cm_create(&prof, &req_cfg);
    rnic_cm_device* rsp = rnic_cm_create(&prof, &rsp_cfg);
    if (req == nullptr || rsp == nullptr) {
        rnic_cm_destroy(req);
        rnic_cm_destroy(rsp);
        throw std::runtime_error("E1 endpoint creation failed");
    }

    enum class EvKind { TxFin, Arrival, AckDeliver, NakReply };
    struct WireItem {
        EvKind kind{EvKind::TxFin};
        std::uint64_t token{0};
        rnic_cm_packet pkt{};
        std::uint32_t nak_psn{0};
        bool dropped{false};
    };
    std::map<std::pair<std::uint64_t, std::uint64_t>, WireItem> wire;
    std::uint64_t seq = 1;
    const std::uint64_t one_way_ps = prof.wire_round_trip_floor_ps / 2;

    std::map<std::uint32_t, std::uint32_t> attempts_by_psn;
    std::uint64_t posted = 0;
    std::uint64_t completed = 0;
    std::uint64_t lost_packets = 0;
    std::uint64_t now_ps = 0;
    std::vector<rnic_cm_packet> tx_pkts(64);
    std::vector<rnic_cm_cqe> cqes(64);
    rnic_cm_nic_counter_set prev_req_nic{};
    bool has_prev_nic = false;

    for (std::uint64_t guard = 0; completed < total_messages; ++guard) {
        if (guard > 5000000ULL) {
            rnic_cm_destroy(req);
            rnic_cm_destroy(rsp);
            throw std::runtime_error("E1 coupled scenario did not converge");
        }
        while (!wire.empty() && wire.begin()->first.first <= now_ps) {
            const std::uint64_t ev_ts = wire.begin()->first.first;
            const WireItem item = wire.begin()->second;
            wire.erase(wire.begin());
            if (item.kind == EvKind::TxFin) {
                rnic_cm_event_info ev{};
                ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                ev.token = item.token;
                if (rnic_cm_event(req, &ev, ev_ts) != RNIC_CM_OK) {
                    throw std::runtime_error("E1 tx_finished failed");
                }
            } else if (item.kind == EvKind::AckDeliver) {
                rnic_cm_event_info ev{};
                ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                ev.token = item.token;
                if (rnic_cm_event(req, &ev, ev_ts) != RNIC_CM_OK) {
                    throw std::runtime_error("E1 packet_delivered failed");
                }
            } else if (item.kind == EvKind::NakReply) {
                rnic_cm_packet nak{};
                nak.kind = RNIC_CM_PACKET_NAK;
                nak.service = RNIC_CM_SERVICE_RC;
                nak.qpn = 11;
                nak.psn = item.nak_psn;
                if (rnic_cm_rx_packet(req, &nak, ev_ts, nullptr) != RNIC_CM_OK) {
                    throw std::runtime_error("E1 NAK delivery failed");
                }
            } else if (item.kind == EvKind::Arrival) {
                if (item.dropped) {
                    continue;
                }
                rnic_cm_event_info arr{};
                arr.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                arr.token = item.token;
                if (rnic_cm_event(req, &arr, ev_ts) != RNIC_CM_OK) {
                    throw std::runtime_error("E1 rx_arrived failed");
                }
                rnic_cm_packet rx_pkt = item.pkt;
                rx_pkt.destination = 2;
                rnic_cm_rx_result res{};
                if (rnic_cm_rx_packet(rsp, &rx_pkt, ev_ts, &res) != RNIC_CM_OK) {
                    throw std::runtime_error("E1 responder rx_packet failed");
                }
                if (res.has_reply != 0 && res.reply_kind == RNIC_CM_PACKET_ACK) {
                    WireItem ack{};
                    ack.kind = EvKind::AckDeliver;
                    ack.token = item.token;
                    wire.emplace(std::make_pair(ev_ts + one_way_ps, seq++), ack);
                } else if (
                    res.has_reply != 0 && res.reply_kind == RNIC_CM_PACKET_NAK) {
                    WireItem nak{};
                    nak.kind = EvKind::NakReply;
                    nak.nak_psn = res.reply_psn;
                    wire.emplace(std::make_pair(ev_ts + one_way_ps, seq++), nak);
                }
            }
        }

        bool newly_posted = false;
        while (posted < total_messages && (posted - completed) < 64) {
            rnic_cm_wqe wqe{};
            wqe.wr_id = posted + 1;
            wqe.destination = 1;
            wqe.payload_bytes = payload_bytes_per_msg;
            wqe.sge_count = 1;
            wqe.signaled = 1;
            std::uint64_t wid = 0;
            const int rc = rnic_cm_post(req, &wqe, now_ps, &wid);
            if (rc == RNIC_CM_ERROR_SQ_FULL) {
                break;
            }
            if (rc != RNIC_CM_OK) {
                throw std::runtime_error("E1 post failed");
            }
            ++posted;
            newly_posted = true;
        }
        if (newly_posted) {
            rnic_cm_doorbell_batch db{};
            rnic_cm_doorbell(req, now_ps, &db);
        }

        std::uint64_t ch = 0;
        rnic_cm_progress(req, now_ps, &ch);
        rnic_cm_progress(rsp, now_ps, &ch);

        std::size_t n_tx = 0;
        do {
            rnic_cm_tx_next(req, tx_pkts.data(), tx_pkts.size(), &n_tx);
            for (std::size_t i = 0; i < n_tx; ++i) {
                const rnic_cm_packet& p = tx_pkts[i];
                const std::uint32_t att = attempts_by_psn[p.psn]++;
                const bool drop_it = should_drop(p.psn, att);
                if (drop_it) {
                    ++lost_packets;
                }
                WireItem fin{};
                fin.kind = EvKind::TxFin;
                fin.token = p.token;
                wire.emplace(std::make_pair(p.issued_at_ps + 300000ULL, seq++), fin);

                WireItem arr{};
                arr.kind = EvKind::Arrival;
                arr.token = p.token;
                arr.pkt = p;
                arr.dropped = drop_it;
                wire.emplace(
                    std::make_pair(p.issued_at_ps + 300000ULL + one_way_ps, seq++),
                    arr);
            }
        } while (n_tx == tx_pkts.size());

        std::size_t n_cqe = 0;
        rnic_cm_poll(req, cqes.data(), cqes.size(), now_ps, &n_cqe);
        completed += n_cqe;
        if (n_cqe > 0) {
            rnic_cm_counter_set c{};
            rnic_cm_nic_counter_set n{};
            rnic_cm_counters(req, &c);
            rnic_cm_nic_counters(req, &n);
            health.checkSnapshot(c, n, has_prev_nic ? &prev_req_nic : nullptr);
            prev_req_nic = n;
            has_prev_nic = true;
        }
        if (completed >= total_messages) {
            break;
        }

        std::optional<std::uint64_t> next_ps;
        std::uint64_t dev_next = 0;
        if (rnic_cm_next_event_ps(req, &dev_next) == RNIC_CM_OK) {
            next_ps = dev_next;
        }
        if (!wire.empty()) {
            const std::uint64_t w_ts = wire.begin()->first.first;
            next_ps = next_ps.has_value() ? std::min(*next_ps, w_ts) : w_ts;
        }
        if (!next_ps.has_value()) {
            break;
        }
        now_ps = std::max(now_ps, *next_ps);
    }

    rnic_cm_nic_counter_set req_nic{};
    rnic_cm_nic_counters(req, &req_nic);
    health.checkDevice(req);
    health.checkDevice(rsp);
    rnic_cm_destroy(req);
    rnic_cm_destroy(rsp);

    CoupledRunStats out;
    out.lost_packets = lost_packets;
    out.packet_seq_err = req_nic.packet_seq_err;
    out.recovery_episodes = req_nic.tx_recovery_episodes;
    out.completions = completed;
    return out;
}

E1Result runE1Oracle(GlobalHealthTracker& health) {
    // Sub-case A: Burst 1 drops PSN 10..17 on attempt 0 (8 pkts) + PSN 12 on
    // attempt 1 (1 replay pkt = 9 lost pkts across >= 2 recovery episodes);
    // 512+ clean deliveries close Burst 1; Burst 2 drops PSN 600..604 on
    // attempt 0 (5 pkts). Total lost = 14, packet_seq_err == 2, episodes >= 3.
    const CoupledRunStats two_burst = runCoupledLossScenario(
        700,
        4096,
        [](std::uint32_t psn, std::uint32_t attempt) {
            if (attempt == 0 && psn >= 10 && psn <= 17) {
                return true;
            }
            if (attempt == 1 && psn == 12) {
                return true;
            }
            if (attempt == 0 && psn >= 600 && psn <= 604) {
                return true;
            }
            return false;
        },
        health);

    // Sub-case B: Periodic single-packet drops spaced every 200 packets (< 512)
    // at PSN 100, 300, ..., 2900 across 3000 PSNs. Burst 1 starts at PSN 100
    // and rolls over at PSN 2700 (2700 - 100 = 2600 >= 2560) -> packet_seq_err == 2.
    const CoupledRunStats rollover = runCoupledLossScenario(
        3020,
        4096,
        [](std::uint32_t psn, std::uint32_t attempt) {
            return attempt == 0 && psn >= 100 && psn <= 2900
                && ((psn - 100) % 200 == 0);
        },
        health);

    E1Result out;
    out.two_burst_lost_packets = two_burst.lost_packets;
    out.two_burst_packet_seq_err = two_burst.packet_seq_err;
    out.two_burst_recovery_episodes = two_burst.recovery_episodes;
    out.span_rollover_packet_seq_err = rollover.packet_seq_err;
    return out;
}

// E2: rx_write_requests opcode filtering across C and DPI-C.
struct E2Result {
    std::uint64_t legacy_rx_write_requests{0};
    std::uint64_t refined_rx_write_requests{0};
    std::uint64_t total_packets_delivered{0};
    bool dpi_parity{false};
};

E2Result runE2Oracle(GlobalHealthTracker& health) {
    struct MsgSpec {
        std::uint8_t opcode;
        std::uint8_t service;
        std::uint32_t packets;
        std::uint32_t count;
    };
    const std::array<MsgSpec, 5> kBatch = {{
        {RNIC_CM_OPCODE_SEND, RNIC_CM_SERVICE_RC, 1, 3},
        {RNIC_CM_OPCODE_SEND_WITH_IMM, RNIC_CM_SERVICE_RC, 1, 2},
        {RNIC_CM_OPCODE_RDMA_WRITE, RNIC_CM_SERVICE_RC, 2, 4},
        {RNIC_CM_OPCODE_RDMA_WRITE_WITH_IMM, RNIC_CM_SERVICE_RC, 2, 3},
        {RNIC_CM_OPCODE_UD_SEND, RNIC_CM_SERVICE_UD, 1, 2},
    }};

    auto run_c_arm = [&](std::uint8_t flags) -> std::pair<std::uint64_t, std::uint64_t> {
        rnic_cm_profile prof{};
        rnic_cm_profile_preset("cx5_100g", &prof);
        rnic_cm_config cfg{};
        cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        cfg.qpn = 7;
        cfg.policy_context_token = 1;
        cfg.sq_depth = 16;
        cfg.cq_depth = 32;
        cfg.packetization = 1;
        cfg.receive = 1;
        cfg.receive_refinements = flags;
        rnic_cm_device* dev = rnic_cm_create(&prof, &cfg);
        if (dev == nullptr) {
            throw std::runtime_error("E2 C create failed");
        }
        std::uint32_t rc_psn = 0;
        std::uint64_t now_ps = 0;
        for (const auto& spec : kBatch) {
            for (std::uint32_t m = 0; m < spec.count; ++m) {
                for (std::uint32_t p = 0; p < spec.packets; ++p) {
                    rnic_cm_packet pkt{};
                    pkt.kind = RNIC_CM_PACKET_DATA;
                    pkt.service = spec.service;
                    pkt.qpn = spec.service == RNIC_CM_SERVICE_UD ? 8u : 7u;
                    pkt.destination = 2;
                    pkt.psn = spec.service == RNIC_CM_SERVICE_RC ? rc_psn++ : 0u;
                    pkt.packet_index = p;
                    pkt.packet_count = spec.packets;
                    pkt.payload_bytes = 1024;
                    pkt.wire_bytes = 1088;
                    pkt.last_of_message =
                        static_cast<std::uint8_t>((p + 1 == spec.packets) ? 1u : 0u);
                    rnic_cm_rx_result res{};
                    if (rnic_cm_rx_packet_opcode(
                            dev, &pkt, spec.opcode, now_ps, &res)
                        != RNIC_CM_OK) {
                        throw std::runtime_error("E2 C rx_packet_opcode failed");
                    }
                    now_ps += 500000ULL;
                }
            }
        }
        rnic_cm_nic_counter_set nic{};
        rnic_cm_nic_counters(dev, &nic);
        health.checkDevice(dev);
        rnic_cm_destroy(dev);
        return {nic.rx_write_requests, nic.rx_packets_delivered};
    };

    // DPI-C arm for refined mode.
    rnic_dpi_config dcfg{};
    dcfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    dcfg.qpn = 7;
    dcfg.policy_context_token = 1;
    dcfg.sq_depth = 16;
    dcfg.cq_depth = 32;
    dcfg.packetization = 1;
    dcfg.receive = 1;
    dcfg.receive_refinements = RNIC_CM_RX_REFINE_WRITE_ONLY_COUNTER;
    void* ddev = rnic_dpi_create_preset("cx5_100g", &dcfg);
    if (ddev == nullptr) {
        throw std::runtime_error("E2 DPI create failed");
    }
    std::uint32_t dpi_psn = 0;
    std::uint64_t dpi_now = 0;
    for (const auto& spec : kBatch) {
        for (std::uint32_t m = 0; m < spec.count; ++m) {
            for (std::uint32_t p = 0; p < spec.packets; ++p) {
                rnic_dpi_packet pkt{};
                pkt.kind = RNIC_CM_PACKET_DATA;
                pkt.service = spec.service;
                pkt.qpn = spec.service == RNIC_CM_SERVICE_UD ? 8u : 7u;
                pkt.destination = 2;
                pkt.psn = spec.service == RNIC_CM_SERVICE_RC ? dpi_psn++ : 0u;
                pkt.packet_index = p;
                pkt.packet_count = spec.packets;
                pkt.payload_bytes = 1024;
                pkt.wire_bytes = 1088;
                pkt.last_of_message = (p + 1 == spec.packets) ? 1u : 0u;
                rnic_dpi_rx_result res{};
                if (rnic_dpi_rx_packet_opcode(
                        ddev, &pkt, spec.opcode, dpi_now, &res)
                    != RNIC_CM_OK) {
                    throw std::runtime_error("E2 DPI rx_packet_opcode failed");
                }
                dpi_now += 500000ULL;
            }
        }
    }
    std::uint64_t dpi_writes = 0;
    rnic_dpi_counter_by_name(ddev, "rx_write_requests", &dpi_writes);
    health.checkDpi(ddev);
    rnic_dpi_destroy(ddev);

    const auto legacy = run_c_arm(RNIC_CM_RX_REFINE_NONE);
    const auto refined = run_c_arm(RNIC_CM_RX_REFINE_WRITE_ONLY_COUNTER);
    E2Result out;
    out.legacy_rx_write_requests = legacy.first;
    out.refined_rx_write_requests = refined.first;
    out.total_packets_delivered = refined.second;
    out.dpi_parity = (dpi_writes == refined.first && legacy.second == refined.second);
    return out;
}

// E3: AETH reply_msn progression across 8-packet RC sequence (C and DPI-C).
struct E3Result {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pairs;
    bool dpi_parity{false};
};

E3Result runE3Oracle(GlobalHealthTracker& health) {
    struct Step {
        std::uint32_t psn;
        std::uint8_t last;
    };
    const std::array<Step, 8> kSeq = {{
        {0, 0},
        {1, 0},
        {2, 1},
        {3, 0},
        {4, 1},
        {2, 1},
        {7, 1},
        {5, 1},
    }};

    rnic_cm_profile prof{};
    rnic_cm_profile_preset("cx5_100g", &prof);
    rnic_cm_config cfg{};
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 9;
    cfg.policy_context_token = 1;
    cfg.sq_depth = 16;
    cfg.cq_depth = 32;
    cfg.packetization = 1;
    cfg.receive = 1;
    cfg.receive_refinements = RNIC_CM_RX_REFINE_ACK_MSN;
    rnic_cm_device* cdev = rnic_cm_create(&prof, &cfg);

    rnic_dpi_config dcfg{};
    dcfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    dcfg.qpn = 9;
    dcfg.policy_context_token = 1;
    dcfg.sq_depth = 16;
    dcfg.cq_depth = 32;
    dcfg.packetization = 1;
    dcfg.receive = 1;
    dcfg.receive_refinements = RNIC_CM_RX_REFINE_ACK_MSN;
    void* ddev = rnic_dpi_create_preset("cx5_100g", &dcfg);
    if (cdev == nullptr || ddev == nullptr) {
        throw std::runtime_error("E3 endpoint create failed");
    }

    E3Result out;
    out.dpi_parity = true;
    for (std::size_t i = 0; i < kSeq.size(); ++i) {
        const std::uint64_t ts = static_cast<std::uint64_t>(i) * 500000ULL;
        rnic_cm_packet cpkt{};
        cpkt.kind = RNIC_CM_PACKET_DATA;
        cpkt.service = RNIC_CM_SERVICE_RC;
        cpkt.qpn = 9;
        cpkt.destination = 2;
        cpkt.psn = kSeq[i].psn;
        cpkt.payload_bytes = 512;
        cpkt.wire_bytes = 576;
        cpkt.last_of_message = kSeq[i].last;
        rnic_cm_rx_result cres{};
        if (rnic_cm_rx_packet(cdev, &cpkt, ts, &cres) != RNIC_CM_OK
            || cres.has_reply == 0) {
            throw std::runtime_error("E3 C rx_packet failed");
        }

        rnic_dpi_packet dpkt{};
        std::memcpy(&dpkt, &cpkt, sizeof(dpkt));
        rnic_dpi_rx_result dres{};
        if (rnic_dpi_rx_packet(ddev, &dpkt, ts, &dres) != RNIC_CM_OK
            || dres.has_reply == 0) {
            throw std::runtime_error("E3 DPI rx_packet failed");
        }
        out.pairs.emplace_back(cres.reply_psn, cres.reply_msn);
        if (cres.reply_psn != dres.reply_psn || cres.reply_msn != dres.reply_msn
            || cres.reply_kind != dres.reply_kind) {
            out.dpi_parity = false;
        }
    }
    health.checkDevice(cdev);
    health.checkDpi(ddev);
    rnic_cm_destroy(cdev);
    rnic_dpi_destroy(ddev);
    return out;
}

// E4: Responder ACK coalescing in-place merge and timer flush oracle.
struct E4Result {
    std::uint32_t first_merged_reply_psn{0};
    std::uint32_t first_merged_reply_msn{0};
    std::uint64_t flush_timestamp_ps{0};
    std::uint32_t second_merged_reply_psn{0};
    std::uint32_t second_merged_reply_msn{0};
    std::uint64_t total_tx_packets_phy{0};
    std::uint64_t total_tx_bytes_phy{0};
    bool suppressed_intermediate{false};
    bool dpi_parity{false};
};

E4Result runE4Oracle(GlobalHealthTracker& health) {
    rnic_cm_profile prof{};
    rnic_cm_profile_preset("cx5_100g", &prof);
    rnic_cm_config cfg{};
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 12;
    cfg.policy_context_token = 1;
    cfg.sq_depth = 16;
    cfg.cq_depth = 32;
    cfg.packetization = 1;
    cfg.receive = 1;
    rnic_cm_device* cdev = rnic_cm_create(&prof, &cfg);

    rnic_dpi_config dcfg{};
    std::memcpy(&dcfg, &cfg, sizeof(dcfg));
    void* ddev = rnic_dpi_create_preset("cx5_100g", &dcfg);
    if (cdev == nullptr || ddev == nullptr) {
        throw std::runtime_error("E4 create failed");
    }
    const std::uint8_t flags = static_cast<std::uint8_t>(
        RNIC_CM_RX_REFINE_ACK_COALESCING | RNIC_CM_RX_REFINE_ACK_MSN);
    if (rnic_cm_set_rx_refinements(cdev, flags, 4u, 2000000ULL) != RNIC_CM_OK
        || rnic_dpi_set_rx_refinements(ddev, flags, 4u, 2000000ULL)
            != RNIC_CM_OK) {
        throw std::runtime_error("E4 set_rx_refinements failed");
    }

    E4Result out;
    out.suppressed_intermediate = true;
    out.dpi_parity = true;

    for (std::uint32_t psn = 0; psn < 6; ++psn) {
        const std::uint64_t ts = static_cast<std::uint64_t>(psn) * 500000ULL;
        rnic_cm_packet cpkt{};
        cpkt.kind = RNIC_CM_PACKET_DATA;
        cpkt.service = RNIC_CM_SERVICE_RC;
        cpkt.qpn = 12;
        cpkt.destination = 2;
        cpkt.psn = psn;
        cpkt.payload_bytes = 256;
        cpkt.wire_bytes = 320;
        cpkt.last_of_message = 1;
        rnic_cm_rx_result cres{};
        rnic_cm_rx_packet(cdev, &cpkt, ts, &cres);

        rnic_dpi_packet dpkt{};
        std::memcpy(&dpkt, &cpkt, sizeof(dpkt));
        rnic_dpi_rx_result dres{};
        rnic_dpi_rx_packet(ddev, &dpkt, ts, &dres);

        if (cres.has_reply != dres.has_reply) {
            out.dpi_parity = false;
        }
        if (psn == 3) {
            if (cres.has_reply == 0) {
                out.suppressed_intermediate = false;
            }
            out.first_merged_reply_psn = cres.reply_psn;
            out.first_merged_reply_msn = cres.reply_msn;
            if (dres.reply_psn != cres.reply_psn
                || dres.reply_msn != cres.reply_msn) {
                out.dpi_parity = false;
            }
        } else {
            if (cres.has_reply != 0) {
                out.suppressed_intermediate = false;
            }
        }
    }

    std::uint64_t c_next = 0;
    std::uint64_t d_next = 0;
    if (rnic_cm_next_event_ps(cdev, &c_next) != RNIC_CM_OK
        || rnic_dpi_next_event_ps(ddev, &d_next) != RNIC_CM_OK
        || c_next != d_next) {
        out.dpi_parity = false;
    }
    out.flush_timestamp_ps = c_next;

    std::uint64_t ch = 0;
    rnic_cm_progress(cdev, c_next, &ch);
    rnic_dpi_progress(ddev, d_next, &ch);

    std::uint32_t c_has = 0;
    std::uint32_t d_has = 0;
    rnic_cm_rx_result c_flushed{};
    rnic_dpi_rx_result d_flushed{};
    rnic_cm_rx_pop_reply(cdev, &c_has, &c_flushed);
    rnic_dpi_rx_pop_reply(ddev, &d_has, &d_flushed);
    if (c_has != 1 || d_has != 1 || c_flushed.reply_psn != d_flushed.reply_psn
        || c_flushed.reply_msn != d_flushed.reply_msn) {
        out.dpi_parity = false;
    }
    out.second_merged_reply_psn = c_flushed.reply_psn;
    out.second_merged_reply_msn = c_flushed.reply_msn;

    rnic_cm_nic_counter_set cnic{};
    rnic_cm_nic_counters(cdev, &cnic);
    out.total_tx_packets_phy = cnic.tx_packets_phy;
    out.total_tx_bytes_phy = cnic.tx_bytes_phy;

    health.checkDevice(cdev);
    health.checkDpi(ddev);
    rnic_cm_destroy(cdev);
    rnic_dpi_destroy(ddev);
    return out;
}

// E5: Responder RQ credit consumption and RNR NAK oracle.
struct E5Result {
    std::uint64_t final_rx_write_requests{0};
    std::uint32_t rnr_reply_psn{0};
    std::uint32_t rnr_reply_msn{0};
    std::uint64_t out_of_sequence{0};
    std::uint32_t final_msn{0};
    std::uint64_t final_rq_available{0};
    bool exact_intermediate{false};
    bool dpi_parity{false};
};

E5Result runE5Oracle(GlobalHealthTracker& health) {
    const std::uint8_t flags = static_cast<std::uint8_t>(
        RNIC_CM_RX_REFINE_RQ_RNR | RNIC_CM_RX_REFINE_WRITE_ONLY_COUNTER
        | RNIC_CM_RX_REFINE_ACK_MSN);
    rnic_cm_profile prof{};
    rnic_cm_profile_preset("cx5_100g", &prof);
    rnic_cm_config cfg{};
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 15;
    cfg.policy_context_token = 1;
    cfg.sq_depth = 16;
    cfg.cq_depth = 32;
    cfg.packetization = 1;
    cfg.receive = 1;
    cfg.receive_refinements = flags;

    rnic_cm_device* cdev = rnic_cm_create(&prof, &cfg);
    rnic_dpi_config dcfg{};
    std::memcpy(&dcfg, &cfg, sizeof(dcfg));
    void* ddev = rnic_dpi_create_preset("cx5_100g", &dcfg);
    if (cdev == nullptr || ddev == nullptr) {
        throw std::runtime_error("E5 create failed");
    }

    rnic_cm_post_recv(cdev, 15u, 2u);
    rnic_dpi_post_recv(ddev, 15u, 2u);

    auto send_both = [&](std::uint32_t psn,
                         std::uint32_t idx,
                         std::uint32_t cnt,
                         std::uint8_t op,
                         std::uint8_t kind,
                         std::uint64_t ts,
                         rnic_cm_rx_result* out_c,
                         rnic_dpi_rx_result* out_d) {
        rnic_cm_packet cp{};
        cp.kind = kind;
        cp.service = RNIC_CM_SERVICE_RC;
        cp.qpn = 15;
        cp.destination = 2;
        cp.psn = psn;
        cp.packet_index = idx;
        cp.packet_count = cnt;
        cp.payload_bytes = 512;
        cp.wire_bytes = 576;
        cp.last_of_message =
            static_cast<std::uint8_t>((idx + 1 == cnt) ? 1u : 0u);
        if (rnic_cm_rx_packet_opcode(cdev, &cp, op, ts, out_c) != RNIC_CM_OK) {
            throw std::runtime_error("E5 C rx_packet_opcode failed");
        }
        rnic_dpi_packet dp{};
        std::memcpy(&dp, &cp, sizeof(dp));
        if (rnic_dpi_rx_packet_opcode(ddev, &dp, op, ts, out_d) != RNIC_CM_OK) {
            throw std::runtime_error("E5 DPI rx_packet_opcode failed");
        }
    };

    rnic_cm_rx_result cr{};
    rnic_dpi_rx_result dr{};
    // 2 RDMA_WRITE messages (PSN 0, 1): consume 0 RQ credits.
    send_both(0, 0, 1, RNIC_CM_OPCODE_RDMA_WRITE, RNIC_CM_PACKET_DATA, 0, &cr, &dr);
    send_both(
        1, 0, 1, RNIC_CM_OPCODE_RDMA_WRITE, RNIC_CM_PACKET_DATA, 500000, &cr, &dr);
    std::uint64_t rq_after_writes = 0;
    rnic_cm_rq_available(cdev, 15u, &rq_after_writes);

    // 2-packet SEND (PSN 2, 3) + 1-packet SEND_WITH_IMM (PSN 4): consume 2 credits.
    send_both(2, 0, 2, RNIC_CM_OPCODE_SEND, RNIC_CM_PACKET_DATA, 1000000, &cr, &dr);
    send_both(3, 1, 2, RNIC_CM_OPCODE_SEND, RNIC_CM_PACKET_DATA, 1500000, &cr, &dr);
    send_both(
        4,
        0,
        1,
        RNIC_CM_OPCODE_SEND_WITH_IMM,
        RNIC_CM_PACKET_DATA,
        2000000,
        &cr,
        &dr);
    std::uint64_t rq_after_sends = 99;
    rnic_cm_rq_available(cdev, 15u, &rq_after_sends);
    const std::uint32_t msn_after_sends = cr.reply_msn;

    // Next SEND (PSN 5) hits RNR NAK.
    rnic_cm_rx_result rnr_c{};
    rnic_dpi_rx_result rnr_d{};
    send_both(
        5, 0, 1, RNIC_CM_OPCODE_SEND, RNIC_CM_PACKET_DATA, 2500000, &rnr_c, &rnr_d);

    // Replenish 1 RQ credit and retry PSN 5.
    rnic_cm_post_recv(cdev, 15u, 1u);
    rnic_dpi_post_recv(ddev, 15u, 1u);
    rnic_cm_rx_result retry_c{};
    rnic_dpi_rx_result retry_d{};
    send_both(
        5,
        0,
        1,
        RNIC_CM_OPCODE_SEND,
        RNIC_CM_PACKET_RETRANSMISSION,
        3000000,
        &retry_c,
        &retry_d);

    std::uint64_t final_rq_c = 99;
    std::uint64_t final_rq_d = 99;
    rnic_cm_rq_available(cdev, 15u, &final_rq_c);
    rnic_dpi_rq_available(ddev, 15u, &final_rq_d);
    rnic_cm_nic_counter_set cnic{};
    rnic_cm_nic_counters(cdev, &cnic);

    E5Result out;
    out.final_rx_write_requests = cnic.rx_write_requests;
    out.rnr_reply_psn = rnr_c.reply_psn;
    out.rnr_reply_msn = rnr_c.reply_msn;
    out.out_of_sequence = cnic.out_of_sequence;
    out.final_msn = retry_c.reply_msn;
    out.final_rq_available = final_rq_c;
    out.exact_intermediate =
        (rq_after_writes == 2 && rq_after_sends == 0 && msn_after_sends == 4
         && rnr_c.outcome == RNIC_CM_RX_DISCARDED_RNR
         && rnr_c.reply_kind == RNIC_CM_PACKET_RNR_NAK
         && retry_c.outcome == RNIC_CM_RX_DELIVERED
         && retry_c.reply_kind == RNIC_CM_PACKET_ACK
         && retry_c.reply_psn == 5);
    out.dpi_parity =
        (rnr_d.outcome == RNIC_CM_RX_DISCARDED_RNR
         && rnr_d.reply_kind == RNIC_CM_PACKET_RNR_NAK
         && rnr_d.reply_psn == rnr_c.reply_psn
         && rnr_d.reply_msn == rnr_c.reply_msn
         && retry_d.reply_msn == retry_c.reply_msn
         && final_rq_d == final_rq_c);

    health.checkDevice(cdev);
    health.checkDpi(ddev);
    rnic_cm_destroy(cdev);
    rnic_dpi_destroy(ddev);
    return out;
}

// E6: Staged dual-gated DCQCN 5-stage recovery and 74-counter DPI-C replay oracle.
struct E6Result {
    std::uint64_t post_cut_target_bps{0};
    std::uint64_t post_cut_current_bps{0};
    std::uint64_t slow_restart_count{0};
    std::uint64_t slow_restart_trans_count{0};
    std::vector<std::uint64_t> fast_recovery_rates_bps;
    std::uint64_t round10_additive_target_bps{0};
    std::uint64_t hyper_round11_target_bps{0};
    std::uint64_t hyper_round12_target_bps{0};
    std::uint64_t first_diff_line{999};
    std::uint32_t total_named_counters{0};
    bool single_gate_holds_verified{false};
    bool replay_ok{false};
};

E6Result runE6Oracle(const fs::path& work_dir, GlobalHealthTracker& health) {
    rnic_cm_profile prof{};
    rnic_cm_profile_preset("cx5_100g", &prof);
    std::memset(prof.name, 0, sizeof(prof.name));
    std::memcpy(prof.name, "cx5_staged_e6", 13);
    prof.dcqcn_alpha_init_ppm = 1000000ULL;
    prof.dcqcn_alpha_gain_ppm = 1000000ULL;
    prof.dcqcn_alpha_update_ps = 1000000000ULL;          // 1 ms
    prof.dcqcn_rate_increase_interval_ps = 1000000000ULL; // T_gate = 1 ms
    prof.dcqcn_byte_reset = 8320ULL;                      // B_gate = 2 * 4160 B
    prof.dcqcn_rate_increase_step_bps = 1000000000ULL;    // R_AI = 1 Gb/s
    prof.dcqcn_rate_step_bps = 2000000000ULL;             // R_HAI = 2 Gb/s
    prof.dcqcn_rate_reduce_ps = 0ULL;

    rnic_cm_config cfg{};
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 21;
    cfg.policy_context_token = 1;
    cfg.sq_depth = 32;
    cfg.cq_depth = 64;
    cfg.packetization = 1;
    cfg.receive = 1;
    cfg.congestion_control = 1;
    cfg.staged_dcqcn = 1;
    cfg.trace_enabled = 1;

    rnic_cm_device* dev = rnic_cm_create(&prof, &cfg);
    if (dev == nullptr) {
        throw std::runtime_error("E6 create failed");
    }

    auto read_cnt = [&](const char* name) -> std::uint64_t {
        std::uint64_t v = 0;
        if (rnic_cm_counter(dev, name, &v) != RNIC_CM_OK) {
            throw std::runtime_error(std::string("E6 counter read failed: ") + name);
        }
        return v;
    };

    // Helper that posts `pkt_count` 1-packet (4096 B payload = 4160 B wire)
    // WQEs at `start_ps` and steps the endpoint cleanly through completion.
    std::uint64_t next_wr = 1;
    auto send_packets_and_retire = [&](std::uint32_t pkt_count,
                                       std::uint64_t& clock_ps) {
        for (std::uint32_t i = 0; i < pkt_count; ++i) {
            rnic_cm_wqe wqe{};
            wqe.wr_id = next_wr++;
            wqe.destination = 1;
            wqe.payload_bytes = 4096;
            wqe.sge_count = 1;
            wqe.signaled = 1;
            std::uint64_t wid = 0;
            if (rnic_cm_post(dev, &wqe, clock_ps, &wid) != RNIC_CM_OK) {
                throw std::runtime_error("E6 post failed");
            }
        }
        rnic_cm_doorbell_batch db{};
        rnic_cm_doorbell(dev, clock_ps, &db);

        std::map<std::uint64_t, std::vector<std::uint64_t>> wire;
        std::uint32_t retired = 0;
        std::array<rnic_cm_packet, 16> pkts{};
        std::array<rnic_cm_cqe, 16> cqes{};
        for (std::uint32_t guard = 0; retired < pkt_count && guard < 256; ++guard) {
            while (!wire.empty() && wire.begin()->first <= clock_ps) {
                const std::uint64_t due = wire.begin()->first;
                const auto toks = wire.begin()->second;
                wire.erase(wire.begin());
                for (std::uint64_t tok : toks) {
                    rnic_cm_event_info ev{};
                    ev.token = tok;
                    ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                    rnic_cm_event(dev, &ev, due);
                    ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                    rnic_cm_event(dev, &ev, due);
                    ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                    rnic_cm_event(dev, &ev, due);
                }
            }
            std::uint64_t ch = 0;
            rnic_cm_progress(dev, clock_ps, &ch);
            std::size_t n_tx = 0;
            rnic_cm_tx_next(dev, pkts.data(), pkts.size(), &n_tx);
            for (std::size_t i = 0; i < n_tx; ++i) {
                wire[pkts[i].issued_at_ps + 10000ULL].push_back(pkts[i].token);
            }
            std::size_t n_cqe = 0;
            rnic_cm_poll(dev, cqes.data(), cqes.size(), clock_ps, &n_cqe);
            retired += static_cast<std::uint32_t>(n_cqe);
            if (retired >= pkt_count) {
                break;
            }
            std::optional<std::uint64_t> next_ps;
            std::uint64_t dnext = 0;
            if (rnic_cm_next_event_ps(dev, &dnext) == RNIC_CM_OK) {
                next_ps = dnext;
            }
            if (!wire.empty()) {
                const std::uint64_t wdue = wire.begin()->first;
                next_ps = next_ps.has_value() ? std::min(*next_ps, wdue) : wdue;
            }
            if (!next_ps.has_value()) {
                break;
            }
            clock_ps = std::max(clock_ps, *next_ps);
        }
        if (retired != pkt_count) {
            throw std::runtime_error("E6 packet batch did not retire");
        }
    };

    E6Result out;
    std::uint64_t now_ps = 0;
    // Set starting R_C = 80 Gb/s, then deliver 1 CNP at t = 0.
    rnic_cm_event_info rate_ev{};
    rate_ev.kind = RNIC_CM_EVENT_RATE_UPDATED;
    rate_ev.token = 80000000000ULL;
    if (rnic_cm_event(dev, &rate_ev, now_ps) != RNIC_CM_OK) {
        throw std::runtime_error("E6 RATE_UPDATED failed");
    }
    rnic_cm_event_info cnp_ev{};
    cnp_ev.kind = RNIC_CM_EVENT_CNP_RECEIVED;
    if (rnic_cm_event(dev, &cnp_ev, now_ps) != RNIC_CM_OK) {
        throw std::runtime_error("E6 CNP_RECEIVED failed");
    }

    out.post_cut_target_bps = read_cnt("rp_target_rate_bps");
    out.post_cut_current_bps = read_cnt("rp_current_rate_bps");
    out.slow_restart_count = read_cnt("roce_slow_restart");
    out.slow_restart_trans_count = read_cnt("roce_slow_restart_trans");

    // Probe 1 (timer-only): send 1 packet (4160 B < 8320 B) and advance to 1.0 ms.
    send_packets_and_retire(1, now_ps);
    now_ps = 1000000000ULL;
    std::uint64_t ch = 0;
    rnic_cm_progress(dev, now_ps, &ch);
    const bool timer_only_held =
        (read_cnt("rp_recovery_stage") == 0
         && read_cnt("rp_current_rate_bps") == 40000000000ULL);

    // Send 2nd packet at t >= 1.0 ms -> completes Round 1 (stage 1, R_C = 60e9).
    send_packets_and_retire(1, now_ps);
    const std::uint64_t r1_end_ps = now_ps;
    const bool round1_stage_ok = (read_cnt("rp_recovery_stage") == 1);
    out.fast_recovery_rates_bps.push_back(read_cnt("rp_current_rate_bps"));

    // Probe 2 (byte-only): send 2 packets (8320 B >= 8320 B) and advance to +0.5 ms (< 1 ms).
    send_packets_and_retire(2, now_ps);
    now_ps = r1_end_ps + 500000000ULL;
    rnic_cm_progress(dev, now_ps, &ch);
    const bool byte_only_held =
        (read_cnt("rp_recovery_stage") == 1
         && read_cnt("rp_current_rate_bps") == 60000000000ULL);

    // Advance to r1_end_ps + 1.0 ms -> completes Round 2 (stage 2, R_C = 70e9).
    now_ps = r1_end_ps + 1000000000ULL;
    rnic_cm_progress(dev, now_ps, &ch);
    const bool round2_stage_ok = (read_cnt("rp_recovery_stage") == 2);
    out.fast_recovery_rates_bps.push_back(read_cnt("rp_current_rate_bps"));

    out.single_gate_holds_verified =
        timer_only_held && byte_only_held && round1_stage_ok && round2_stage_ok;

    // Rounds 3, 4, 5 (Fast Recovery stages 3..5).
    for (std::uint32_t r = 3; r <= 5; ++r) {
        const std::uint64_t base_ps = now_ps;
        send_packets_and_retire(2, now_ps);
        now_ps = std::max<std::uint64_t>(now_ps, base_ps + UINT64_C(1000000000));
        rnic_cm_progress(dev, now_ps, &ch);
        if (read_cnt("rp_recovery_stage") != r) {
            out.single_gate_holds_verified = false;
        }
        out.fast_recovery_rates_bps.push_back(read_cnt("rp_current_rate_bps"));
    }

    // Additive rounds 6..10 (stage 6 -> R_T = 85e9).
    for (std::uint32_t r = 6; r <= 10; ++r) {
        const std::uint64_t base_ps = now_ps;
        send_packets_and_retire(2, now_ps);
        now_ps = std::max<std::uint64_t>(now_ps, base_ps + UINT64_C(1000000000));
        rnic_cm_progress(dev, now_ps, &ch);
        if (read_cnt("rp_recovery_stage") != 6) {
            out.single_gate_holds_verified = false;
        }
    }
    out.round10_additive_target_bps = read_cnt("rp_target_rate_bps");

    // Hyper round 11 (stage 7 -> R_T = 87e9).
    {
        const std::uint64_t base_ps = now_ps;
        send_packets_and_retire(2, now_ps);
        now_ps = std::max<std::uint64_t>(now_ps, base_ps + UINT64_C(1000000000));
        rnic_cm_progress(dev, now_ps, &ch);
        if (read_cnt("rp_recovery_stage") != 7) {
            out.single_gate_holds_verified = false;
        }
        out.hyper_round11_target_bps = read_cnt("rp_target_rate_bps");
    }
    // Hyper round 12 (stage 7 -> R_T = 91e9).
    {
        const std::uint64_t base_ps = now_ps;
        send_packets_and_retire(2, now_ps);
        now_ps = std::max<std::uint64_t>(now_ps, base_ps + UINT64_C(1000000000));
        rnic_cm_progress(dev, now_ps, &ch);
        if (read_cnt("rp_recovery_stage") != 7) {
            out.single_gate_holds_verified = false;
        }
        out.hyper_round12_target_bps = read_cnt("rp_target_rate_bps");
    }

    const fs::path trace_path = work_dir / "e6_staged_dcqcn.trace";
    if (rnic_cm_trace(dev, trace_path.string().c_str()) != RNIC_CM_OK) {
        throw std::runtime_error("E6 trace write failed");
    }
    rnic_cm_counter_set expected_dev{};
    rnic_cm_nic_counter_set expected_nic{};
    rnic_cm_counters(dev, &expected_dev);
    rnic_cm_nic_counters(dev, &expected_nic);
    health.checkDevice(dev);
    rnic_cm_destroy(dev);

    // Append inline 74-counter check line to verify named counter assertions too.
    {
        std::ofstream app(trace_path, std::ios::binary | std::ios::app);
        app << now_ps << " counters"
            << " roce_slow_restart=" << expected_nic.roce_slow_restart
            << " roce_slow_restart_trans=" << expected_nic.roce_slow_restart_trans
            << " rp_target_rate_bps=" << expected_nic.rp_target_rate_bps
            << " rp_recovery_stage=" << expected_nic.rp_recovery_stage
            << " rp_alpha_updates=" << expected_nic.rp_alpha_updates << '\n';
    }

    rnic_dpi_profile_params dprof{};
    rnic_dpi_profile_preset("cx5_100g", &dprof);
    dprof.dcqcn_alpha_init_ppm = 1000000ULL;
    dprof.dcqcn_alpha_gain_ppm = 1000000ULL;
    dprof.dcqcn_alpha_update_ps = 1000000000ULL;
    dprof.dcqcn_rate_increase_interval_ps = 1000000000ULL;
    dprof.dcqcn_byte_reset = 8320ULL;
    dprof.dcqcn_rate_increase_step_bps = 1000000000ULL;
    dprof.dcqcn_rate_step_bps = 2000000000ULL;
    dprof.dcqcn_rate_reduce_ps = 0ULL;

    rnic_dpi_replay_options opts{};
    opts.version = SIMLLM_RNIC_DPI_ABI_VERSION;
    opts.use_caller_profile = 1;
    opts.has_config_overrides = 1;
    opts.policy_context_token = 1;
    opts.receive = 1;
    opts.congestion_control = 1;
    opts.staged_dcqcn = 1;

    rnic_dpi_replay_report rep{};
    rnic_dpi_counter_set replay_dev{};
    rnic_dpi_nic_counter_set replay_nic{};
    const int32_t rc = rnic_dpi_replay_trace_file(
        trace_path.string().c_str(),
        &opts,
        "cx5_staged_e6",
        "",
        &dprof,
        &rep,
        &replay_dev,
        &replay_nic);

    out.total_named_counters = rnic_dpi_counter_count();
    out.first_diff_line = rep.first_diff_line;
    out.replay_ok =
        (rc == RNIC_CM_OK && rep.first_diff_line == 0
         && std::memcmp(&replay_dev, &expected_dev, sizeof(expected_dev)) == 0
         && std::memcmp(&replay_nic, &expected_nic, sizeof(expected_nic)) == 0
         && rnic_cm_counter_count() == 74u
         && rnic_dpi_counter_count() == 74u);
    return out;
}

// B2: ACK coalescing window K in {1, 2, 4, 8} x inter-arrival gap in {250000, 3000000} ps.
struct B2Result {
    std::vector<std::uint32_t> coalesce_windows{1, 2, 4, 8};
    std::vector<std::uint64_t> inter_packet_gaps_ps{250000, 3000000};
    std::vector<std::uint64_t> sub_hold_emitted_acks;
    std::vector<std::uint64_t> super_hold_emitted_acks;
    std::uint32_t final_reply_psn{0};
    std::uint32_t final_reply_msn{0};
    bool all_invariants_ok{true};
};

B2Result runB2Sweep(GlobalHealthTracker& health) {
    B2Result out;
    const std::uint8_t flags = static_cast<std::uint8_t>(
        RNIC_CM_RX_REFINE_ACK_COALESCING | RNIC_CM_RX_REFINE_ACK_MSN);
    for (std::uint64_t gap_ps : out.inter_packet_gaps_ps) {
        for (std::uint32_t k_win : out.coalesce_windows) {
            rnic_cm_profile prof{};
            rnic_cm_profile_preset("cx5_100g", &prof);
            rnic_cm_config cfg{};
            cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
            cfg.qpn = 33;
            cfg.policy_context_token = 1;
            cfg.sq_depth = 16;
            cfg.cq_depth = 32;
            cfg.packetization = 1;
            cfg.receive = 1;
            rnic_cm_device* dev = rnic_cm_create(&prof, &cfg);
            if (dev == nullptr
                || rnic_cm_set_rx_refinements(dev, flags, k_win, 2000000ULL)
                    != RNIC_CM_OK) {
                throw std::runtime_error("B2 setup failed");
            }

            std::uint64_t emitted_acks = 0;
            std::uint32_t last_psn = 0;
            std::uint32_t last_msn = 0;
            std::uint64_t now_ps = 0;
            for (std::uint32_t i = 0; i < 64; ++i) {
                const std::uint64_t target_ts =
                    static_cast<std::uint64_t>(i) * gap_ps;
                for (;;) {
                    std::uint64_t next_ev = 0;
                    if (rnic_cm_next_event_ps(dev, &next_ev) != RNIC_CM_OK
                        || next_ev > target_ts) {
                        break;
                    }
                    now_ps = next_ev;
                    std::uint64_t ch = 0;
                    rnic_cm_progress(dev, now_ps, &ch);
                    for (;;) {
                        std::uint32_t has_rep = 0;
                        rnic_cm_rx_result rep{};
                        rnic_cm_rx_pop_reply(dev, &has_rep, &rep);
                        if (!has_rep) {
                            break;
                        }
                        ++emitted_acks;
                        last_psn = rep.reply_psn;
                        last_msn = rep.reply_msn;
                    }
                }
                now_ps = target_ts;
                rnic_cm_packet pkt{};
                pkt.kind = RNIC_CM_PACKET_DATA;
                pkt.service = RNIC_CM_SERVICE_RC;
                pkt.qpn = 33;
                pkt.destination = 2;
                pkt.psn = i;
                pkt.payload_bytes = 256;
                pkt.wire_bytes = 320;
                pkt.last_of_message = 1;
                rnic_cm_rx_result res{};
                rnic_cm_rx_packet(dev, &pkt, now_ps, &res);
                if (res.has_reply != 0) {
                    ++emitted_acks;
                    last_psn = res.reply_psn;
                    last_msn = res.reply_msn;
                }
                for (;;) {
                    std::uint32_t has_rep = 0;
                    rnic_cm_rx_result rep{};
                    rnic_cm_rx_pop_reply(dev, &has_rep, &rep);
                    if (!has_rep) {
                        break;
                    }
                    ++emitted_acks;
                    last_psn = rep.reply_psn;
                    last_msn = rep.reply_msn;
                }
            }
            // Drain any remaining scheduled flush after packet 63.
            for (;;) {
                std::uint64_t next_ev = 0;
                if (rnic_cm_next_event_ps(dev, &next_ev) != RNIC_CM_OK) {
                    break;
                }
                now_ps = next_ev;
                std::uint64_t ch = 0;
                rnic_cm_progress(dev, now_ps, &ch);
                for (;;) {
                    std::uint32_t has_rep = 0;
                    rnic_cm_rx_result rep{};
                    rnic_cm_rx_pop_reply(dev, &has_rep, &rep);
                    if (!has_rep) {
                        break;
                    }
                    ++emitted_acks;
                    last_psn = rep.reply_psn;
                    last_msn = rep.reply_msn;
                }
            }
            rnic_cm_nic_counter_set nic{};
            rnic_cm_nic_counters(dev, &nic);
            if (nic.tx_packets_phy != emitted_acks || last_psn != 63
                || last_msn != 64) {
                out.all_invariants_ok = false;
            }
            out.final_reply_psn = last_psn;
            out.final_reply_msn = last_msn;
            if (gap_ps == 250000ULL) {
                out.sub_hold_emitted_acks.push_back(emitted_acks);
            } else {
                out.super_hold_emitted_acks.push_back(emitted_acks);
            }
            health.checkDevice(dev);
            rnic_cm_destroy(dev);
        }
    }
    return out;
}

// B3: Responder RQ credits in {0, 4, 8, 16} x RDMA_WRITE share in {0, 50, 100}%.
struct B3Cell {
    std::uint64_t posted_rq_credits{0};
    std::uint32_t write_share_percent{0};
    std::uint64_t delivered_messages{0};
    std::uint64_t rnr_naks{0};
    std::uint64_t rx_write_requests{0};
    std::uint64_t out_of_sequence{0};
    bool conservation_exact{false};
};

struct B3Result {
    std::vector<std::uint64_t> posted_rq_credits{0, 4, 8, 16};
    std::vector<std::uint32_t> write_shares_percent{0, 50, 100};
    std::uint64_t max_out_of_sequence{0};
    std::uint64_t write_only_batch_rnr_naks_at_zero_rq{999};
    bool all_cells_exact{true};
    std::vector<B3Cell> cells;
};

B3Result runB3Sweep(GlobalHealthTracker& health) {
    B3Result out;
    const std::uint8_t flags = static_cast<std::uint8_t>(
        RNIC_CM_RX_REFINE_RQ_RNR | RNIC_CM_RX_REFINE_WRITE_ONLY_COUNTER
        | RNIC_CM_RX_REFINE_ACK_MSN);
    for (std::uint64_t credits : out.posted_rq_credits) {
        for (std::uint32_t share : out.write_shares_percent) {
            rnic_cm_profile prof{};
            rnic_cm_profile_preset("cx5_100g", &prof);
            rnic_cm_config cfg{};
            cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
            cfg.qpn = 41;
            cfg.policy_context_token = 1;
            cfg.sq_depth = 16;
            cfg.cq_depth = 32;
            cfg.packetization = 1;
            cfg.receive = 1;
            cfg.receive_refinements = flags;
            rnic_cm_device* dev = rnic_cm_create(&prof, &cfg);
            if (dev == nullptr) {
                throw std::runtime_error("B3 create failed");
            }
            if (credits > 0) {
                if (rnic_cm_post_recv(dev, 41u, credits) != RNIC_CM_OK) {
                    throw std::runtime_error("B3 post_recv failed");
                }
            }

            std::uint64_t write_msgs = 0;
            std::uint64_t send_msgs = 0;
            std::uint64_t delivered = 0;
            std::uint64_t rnr_naks = 0;
            std::uint32_t next_psn = 0;
            for (std::uint32_t m = 0; m < 16; ++m) {
                const bool is_write =
                    (share == 100) || (share == 50 && (m % 2 == 1));
                const std::uint8_t opcode = static_cast<std::uint8_t>(
                    is_write ? RNIC_CM_OPCODE_RDMA_WRITE : RNIC_CM_OPCODE_SEND);
                if (is_write) {
                    ++write_msgs;
                } else {
                    ++send_msgs;
                }
                rnic_cm_packet pkt{};
                pkt.kind = RNIC_CM_PACKET_DATA;
                pkt.service = RNIC_CM_SERVICE_RC;
                pkt.qpn = 41;
                pkt.destination = 2;
                pkt.psn = next_psn;
                pkt.payload_bytes = 1024;
                pkt.wire_bytes = 1088;
                pkt.last_of_message = 1;
                rnic_cm_rx_result res{};
                if (rnic_cm_rx_packet_opcode(
                        dev, &pkt, opcode, static_cast<std::uint64_t>(m) * 200000ULL, &res)
                    != RNIC_CM_OK) {
                    throw std::runtime_error("B3 rx_packet_opcode failed");
                }
                if (res.outcome == RNIC_CM_RX_DELIVERED) {
                    ++delivered;
                    ++next_psn;
                } else if (
                    res.outcome == RNIC_CM_RX_DISCARDED_RNR
                    && res.has_reply != 0
                    && res.reply_kind == RNIC_CM_PACKET_RNR_NAK) {
                    // Retry on RNR disabled: record first-attempt RNR verdict.
                    ++rnr_naks;
                }
            }
            rnic_cm_nic_counter_set nic{};
            rnic_cm_nic_counters(dev, &nic);
            const std::uint64_t exp_delivered =
                write_msgs + std::min(send_msgs, credits);
            const std::uint64_t exp_rnr =
                send_msgs > credits ? (send_msgs - credits) : 0;
            const bool ok =
                (delivered == exp_delivered
                 && rnr_naks == exp_rnr
                 && nic.rx_write_requests == write_msgs
                 && nic.out_of_sequence == 0);
            if (!ok) {
                out.all_cells_exact = false;
            }
            out.max_out_of_sequence =
                std::max(out.max_out_of_sequence, nic.out_of_sequence);
            if (credits == 0 && share == 100) {
                out.write_only_batch_rnr_naks_at_zero_rq = rnr_naks;
            }
            out.cells.push_back(B3Cell{
                credits,
                share,
                delivered,
                rnr_naks,
                nic.rx_write_requests,
                nic.out_of_sequence,
                ok});
            health.checkDevice(dev);
            rnic_cm_destroy(dev);
        }
    }
    return out;
}

// B4: Contended cx5_100g staged dual-gated DCQCN transient and byte-gate sweep.
class LinkSerializer {
public:
    explicit LinkSerializer(std::uint64_t link_bps) : link_bps_(link_bps) {}

    std::uint64_t serialize(std::uint64_t arrival_ps, std::uint64_t wire_bytes) {
        const std::uint64_t start = std::max(arrival_ps, free_at_ps_);
        const std::uint64_t numer = wire_bytes * 8ULL * kPsPerSec + rem_;
        const std::uint64_t dur = numer / link_bps_;
        rem_ = numer % link_bps_;
        free_at_ps_ = start + dur;
        return free_at_ps_;
    }

private:
    std::uint64_t link_bps_;
    std::uint64_t free_at_ps_{0};
    std::uint64_t rem_{0};
};

class TailDropSwitchPort {
public:
    TailDropSwitchPort(std::uint64_t link_bps, std::uint64_t buffer_bytes)
        : link_bps_(link_bps), buffer_bytes_(buffer_bytes) {}

    std::optional<std::uint64_t> offer(
        std::uint64_t arrival_ps,
        std::uint64_t wire_bytes) {
        if (arrival_ps > last_ps_) {
            const std::uint64_t elapsed = arrival_ps - last_ps_;
            const std::uint64_t bits_num = elapsed * link_bps_ + drain_rem_;
            const std::uint64_t drained_bits = bits_num / kPsPerSec;
            drain_rem_ = bits_num % kPsPerSec;
            const std::uint64_t drained_bytes = drained_bits / 8ULL;
            drain_rem_ += (drained_bits % 8ULL) * kPsPerSec;
            if (drained_bytes >= occ_bytes_) {
                occ_bytes_ = 0;
                drain_rem_ = 0;
            } else {
                occ_bytes_ -= drained_bytes;
            }
            last_ps_ = arrival_ps;
        }
        if (occ_bytes_ + wire_bytes > buffer_bytes_) {
            return std::nullopt;
        }
        occ_bytes_ += wire_bytes;
        const std::uint64_t start = std::max(arrival_ps, free_at_ps_);
        const std::uint64_t numer = wire_bytes * 8ULL * kPsPerSec + ser_rem_;
        const std::uint64_t dur = numer / link_bps_;
        ser_rem_ = numer % link_bps_;
        free_at_ps_ = start + dur;
        return free_at_ps_;
    }

private:
    std::uint64_t link_bps_;
    std::uint64_t buffer_bytes_;
    std::uint64_t last_ps_{0};
    std::uint64_t occ_bytes_{0};
    std::uint64_t drain_rem_{0};
    std::uint64_t free_at_ps_{0};
    std::uint64_t ser_rem_{0};
};

struct B4CellResult {
    std::uint64_t alpha_init_ppm{0};
    std::uint64_t byte_reset_bytes{0};
    double pre_congestion_bps{0.0};
    double first_cut30_ms{-1.0};
    double last_cut_ms{0.0};
    double recovery95_after_last_cut_ms{-1.0};
    std::uint64_t total_cnps_handled{0};
    std::uint64_t max_recovery_stage{0};
};

B4CellResult runOneB4Cell(
    std::uint64_t alpha_init_ppm,
    std::uint64_t byte_reset_bytes,
    GlobalHealthTracker& health) {
    rnic_cm_profile prof{};
    rnic_cm_profile_preset("cx5_100g", &prof);
    // Campaign fan-in drain anchor (99.4 Gb/s) so solo incumbent (98.62 Gb/s)
    // raises 0 CNPs before congestion onset while 2-sender fan-in triggers
    // endpoint-generated CNPs at 283 CNP/s/QP (3.53 ms).
    prof.rx_drain_bps = 99400000000ULL;
    prof.rx_ingress_bytes = 4194304ULL;
    prof.np_cnp_threshold_bytes = 131008ULL;
    prof.cnp_min_interval_ps = 3530000000ULL;
    prof.dcqcn_alpha_init_ppm = alpha_init_ppm;
    prof.dcqcn_alpha_gain_ppm = 15625ULL;
    prof.dcqcn_alpha_update_ps = 200000000ULL;
    prof.dcqcn_rate_floor_bps = 4500000000ULL;
    // Dual-gated 5-stage DCQCN with T_gate = 5 ms, R_HAI = 0, and per-QP
    // additive step = 132,500,000 bps (4 QPs -> 0.106 Gb/s per ms host
    // slope, yielding ~447 ms recovery from ~50% fair share to >= 95%).
    prof.dcqcn_rate_increase_interval_ps = 5000000000ULL;
    prof.dcqcn_rate_increase_step_bps = 132500000ULL;
    prof.dcqcn_rate_step_bps = 0ULL;
    prof.dcqcn_byte_reset = byte_reset_bytes;
    prof.dcqcn_rate_reduce_ps = 4000000ULL;

    constexpr std::size_t kHosts = 2;
    constexpr std::size_t kQpsPerHost = 4;
    constexpr std::size_t kTotalQps = kHosts * kQpsPerHost;
    constexpr std::uint64_t kMsgBytes = 8192ULL;
    constexpr std::uint64_t kSqDepth = 16ULL;
    constexpr std::uint64_t kCompStartPs = 20ULL * kPsPerMs;
    constexpr std::uint64_t kCompStopPs = 520ULL * kPsPerMs;
    constexpr std::uint64_t kRunEndPs = 1550ULL * kPsPerMs;

    rnic_cm_config rsp_cfg{};
    rsp_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    rsp_cfg.qpn = 1;
    rsp_cfg.source = 0;
    rsp_cfg.policy_context_token = 1;
    rsp_cfg.sq_depth = 16;
    rsp_cfg.cq_depth = 32;
    rsp_cfg.packetization = 1;
    rsp_cfg.receive = 1;
    rsp_cfg.congestion_control = 1;
    rnic_cm_device* responder = rnic_cm_create(&prof, &rsp_cfg);
    if (responder == nullptr) {
        throw std::runtime_error("B4 responder create failed");
    }

    struct QpSender {
        rnic_cm_device* dev{nullptr};
        std::uint32_t qpn{0};
        std::size_t host{0};
        std::uint64_t posted{0};
        std::uint64_t completed{0};
    };
    std::array<QpSender, kTotalQps> senders{};
    for (std::size_t i = 0; i < kTotalQps; ++i) {
        senders[i].qpn = static_cast<std::uint32_t>(i + 2);
        senders[i].host = i / kQpsPerHost;
        rnic_cm_config scfg{};
        scfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        scfg.qpn = senders[i].qpn;
        scfg.source = static_cast<std::uint32_t>(i + 2);
        scfg.policy_context_token = 1;
        scfg.sq_depth = kSqDepth;
        scfg.cq_depth = 32;
        scfg.packetization = 1;
        scfg.receive = 1;
        scfg.congestion_control = 1;
        scfg.queue_pairs_per_port = static_cast<std::uint8_t>(kQpsPerHost);
        scfg.staged_dcqcn = 1;
        senders[i].dev = rnic_cm_create(&prof, &scfg);
        if (senders[i].dev == nullptr) {
            throw std::runtime_error("B4 sender create failed");
        }
    }

    const std::uint64_t one_way_ps = prof.wire_round_trip_floor_ps / 2;
    std::array<LinkSerializer, kHosts> uplinks{
        LinkSerializer(prof.link_bps), LinkSerializer(prof.link_bps)};
    LinkSerializer reverse_link(prof.link_bps);
    TailDropSwitchPort switch_egress(prof.link_bps, 5200000ULL);

    enum class WKind { TxFin, Arrival, AckDeliv, NakRep, CnpNotice };
    struct WEvent {
        WKind kind{WKind::TxFin};
        std::size_t sender_idx{0};
        std::uint64_t token{0};
        rnic_cm_packet pkt{};
        std::uint32_t psn{0};
        bool dropped{false};
    };
    std::map<std::pair<std::uint64_t, std::uint64_t>, WEvent> wire;
    std::uint64_t seq = 1;

    auto host0StandingRateBps = [&]() -> std::uint64_t {
        std::uint64_t sum = 0;
        for (std::size_t i = 0; i < kQpsPerHost; ++i) {
            rnic_cm_nic_counter_set nic{};
            rnic_cm_nic_counters(senders[i].dev, &nic);
            sum += nic.rp_current_rate_bps;
        }
        return sum;
    };

    const std::uint64_t pre_rate_bps = host0StandingRateBps();
    std::optional<std::uint64_t> first_cut30_ps;
    std::uint64_t last_cut_ps = kCompStartPs;
    std::uint64_t prev_host0_cuts = 0;
    std::optional<std::uint64_t> recover95_ps;
    std::uint64_t max_stage = 0;

    std::vector<rnic_cm_packet> drained(32);
    std::vector<rnic_cm_cqe> cqes(32);
    std::uint64_t now_ps = 0;

    while (now_ps < kRunEndPs) {
        while (!wire.empty() && wire.begin()->first.first <= now_ps) {
            const std::uint64_t ts = wire.begin()->first.first;
            const WEvent ev = wire.begin()->second;
            wire.erase(wire.begin());
            if (ev.kind == WKind::TxFin) {
                rnic_cm_event_info info{};
                info.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                info.token = ev.token;
                rnic_cm_event(senders[ev.sender_idx].dev, &info, ts);
            } else if (ev.kind == WKind::AckDeliv) {
                rnic_cm_event_info info{};
                info.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                info.token = ev.token;
                rnic_cm_event(senders[ev.sender_idx].dev, &info, ts);
            } else if (ev.kind == WKind::NakRep) {
                rnic_cm_packet nak{};
                nak.kind = RNIC_CM_PACKET_NAK;
                nak.service = RNIC_CM_SERVICE_RC;
                nak.qpn = senders[ev.sender_idx].qpn;
                nak.psn = ev.psn;
                rnic_cm_rx_packet(senders[ev.sender_idx].dev, &nak, ts, nullptr);
            } else if (ev.kind == WKind::CnpNotice) {
                rnic_cm_event_info cnp{};
                cnp.kind = RNIC_CM_EVENT_CNP_RECEIVED;
                rnic_cm_event(senders[ev.sender_idx].dev, &cnp, ts);
            } else if (ev.kind == WKind::Arrival) {
                if (ev.dropped) {
                    continue;
                }
                rnic_cm_event_info arr{};
                arr.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                arr.token = ev.token;
                rnic_cm_event(senders[ev.sender_idx].dev, &arr, ts);

                rnic_cm_packet inbound = ev.pkt;
                inbound.destination = static_cast<std::uint32_t>(ev.sender_idx + 2);
                rnic_cm_rx_result res{};
                rnic_cm_rx_packet(responder, &inbound, ts, &res);
                if (res.has_cnp != 0) {
                    const std::uint64_t fin =
                        reverse_link.serialize(ts, kCnpWireBytes);
                    WEvent notice{};
                    notice.kind = WKind::CnpNotice;
                    notice.sender_idx = res.cnp_source - 2;
                    wire.emplace(std::make_pair(fin + one_way_ps, seq++), notice);
                }
                if (res.has_reply != 0 && res.reply_kind == RNIC_CM_PACKET_ACK) {
                    WEvent ack{};
                    ack.kind = WKind::AckDeliv;
                    ack.sender_idx = ev.sender_idx;
                    ack.token = ev.token;
                    wire.emplace(std::make_pair(ts + one_way_ps, seq++), ack);
                } else if (
                    res.has_reply != 0 && res.reply_kind == RNIC_CM_PACKET_NAK) {
                    const std::uint64_t fin =
                        reverse_link.serialize(ts, res.reply_wire_bytes);
                    WEvent nak{};
                    nak.kind = WKind::NakRep;
                    nak.sender_idx = ev.sender_idx;
                    nak.psn = res.reply_psn;
                    wire.emplace(std::make_pair(fin + one_way_ps, seq++), nak);
                }
            }
        }

        for (std::size_t i = 0; i < kTotalQps; ++i) {
            QpSender& s = senders[i];
            const bool active = (s.host == 0)
                || (now_ps >= kCompStartPs && now_ps < kCompStopPs);
            bool posted_now = false;
            while (active && (s.posted - s.completed) < kSqDepth) {
                rnic_cm_wqe wqe{};
                wqe.wr_id = s.posted + 1;
                wqe.destination = 1;
                wqe.payload_bytes = kMsgBytes;
                wqe.sge_count = 1;
                wqe.signaled = 1;
                std::uint64_t wid = 0;
                const int rc = rnic_cm_post(s.dev, &wqe, now_ps, &wid);
                if (rc == RNIC_CM_ERROR_SQ_FULL) {
                    break;
                }
                if (rc != RNIC_CM_OK) {
                    throw std::runtime_error("B4 post failed");
                }
                ++s.posted;
                posted_now = true;
            }
            if (posted_now) {
                rnic_cm_doorbell_batch db{};
                rnic_cm_doorbell(s.dev, now_ps, &db);
            }
            std::uint64_t ch = 0;
            rnic_cm_progress(s.dev, now_ps, &ch);

            std::size_t n_tx = 0;
            do {
                rnic_cm_tx_next(s.dev, drained.data(), drained.size(), &n_tx);
                for (std::size_t k = 0; k < n_tx; ++k) {
                    const rnic_cm_packet& p = drained[k];
                    const std::uint64_t fin =
                        uplinks[s.host].serialize(p.issued_at_ps, p.wire_bytes);
                    WEvent f_ev{};
                    f_ev.kind = WKind::TxFin;
                    f_ev.sender_idx = i;
                    f_ev.token = p.token;
                    wire.emplace(std::make_pair(fin, seq++), f_ev);

                    const std::uint64_t at_sw = fin + one_way_ps;
                    const auto dep = switch_egress.offer(at_sw, p.wire_bytes);
                    WEvent a_ev{};
                    a_ev.kind = WKind::Arrival;
                    a_ev.sender_idx = i;
                    a_ev.token = p.token;
                    a_ev.pkt = p;
                    a_ev.dropped = !dep.has_value();
                    const std::uint64_t arr_ts =
                        dep.has_value() ? (*dep + one_way_ps) : at_sw;
                    wire.emplace(std::make_pair(arr_ts, seq++), a_ev);
                }
            } while (n_tx == drained.size());

            std::size_t n_cqe = 0;
            rnic_cm_poll(s.dev, cqes.data(), cqes.size(), now_ps, &n_cqe);
            s.completed += n_cqe;
        }

        // Observe Host 0 aggregate standing rate, cuts, and recovery.
        std::uint64_t host0_rate = 0;
        std::uint64_t host0_cuts = 0;
        for (std::size_t i = 0; i < kQpsPerHost; ++i) {
            rnic_cm_nic_counter_set nic{};
            rnic_cm_nic_counters(senders[i].dev, &nic);
            host0_rate += nic.rp_current_rate_bps;
            host0_cuts += nic.rp_rate_cuts;
            max_stage = std::max(max_stage, nic.rp_recovery_stage);
        }
        if (host0_cuts > prev_host0_cuts) {
            last_cut_ps = now_ps;
            prev_host0_cuts = host0_cuts;
            recover95_ps.reset();
        }
        if (now_ps >= kCompStartPs && !first_cut30_ps.has_value()
            && host0_rate * 100ULL <= pre_rate_bps * 70ULL) {
            first_cut30_ps = now_ps;
        }
        if (now_ps > kCompStopPs && prev_host0_cuts > 0
            && !recover95_ps.has_value()
            && host0_rate * 100ULL >= pre_rate_bps * 95ULL) {
            recover95_ps = now_ps;
            // Once recovered past 95% after competitor exit, we can stop early!
            break;
        }

        std::optional<std::uint64_t> next_ps;
        auto consider = [&next_ps](std::uint64_t t) {
            if (!next_ps.has_value() || t < *next_ps) {
                next_ps = t;
            }
        };
        for (const auto& s : senders) {
            std::uint64_t dnext = 0;
            if (rnic_cm_next_event_ps(s.dev, &dnext) == RNIC_CM_OK) {
                consider(dnext);
            }
        }
        if (!wire.empty()) {
            consider(wire.begin()->first.first);
        }
        if (now_ps < kCompStartPs) {
            consider(kCompStartPs);
        }
        if (now_ps < kCompStopPs) {
            consider(kCompStopPs);
        }
        consider(kRunEndPs);
        if (!next_ps.has_value()) {
            break;
        }
        now_ps = std::max(now_ps, *next_ps);
    }

    std::uint64_t total_cnps = 0;
    for (std::size_t i = 0; i < kQpsPerHost; ++i) {
        rnic_cm_nic_counter_set nic{};
        rnic_cm_nic_counters(senders[i].dev, &nic);
        total_cnps += nic.rp_cnp_handled;
    }
    health.checkDevice(responder);
    rnic_cm_destroy(responder);
    for (auto& s : senders) {
        health.checkDevice(s.dev);
        rnic_cm_destroy(s.dev);
    }

    B4CellResult out;
    out.alpha_init_ppm = alpha_init_ppm;
    out.byte_reset_bytes = byte_reset_bytes;
    out.pre_congestion_bps = static_cast<double>(pre_rate_bps);
    if (first_cut30_ps.has_value()) {
        out.first_cut30_ms =
            static_cast<double>(*first_cut30_ps - kCompStartPs) / 1e9;
    }
    out.last_cut_ms = static_cast<double>(last_cut_ps) / 1e9;
    if (recover95_ps.has_value() && *recover95_ps >= last_cut_ps) {
        out.recovery95_after_last_cut_ms =
            static_cast<double>(*recover95_ps - last_cut_ps) / 1e9;
    }
    out.total_cnps_handled = total_cnps;
    out.max_recovery_stage = max_stage;
    return out;
}

// R1..R8: Eight fail-closed C and DPI-C negative refusal controls.
std::map<std::string, bool> runRefusalControls(GlobalHealthTracker& health) {
    std::map<std::string, bool> res;

    rnic_cm_profile prof{};
    rnic_cm_profile_preset("cx5_100g", &prof);

    // Endpoint without receive (packetization=1, receive=0).
    rnic_cm_config tx_only_cfg{};
    tx_only_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    tx_only_cfg.qpn = 51;
    tx_only_cfg.policy_context_token = 1;
    tx_only_cfg.sq_depth = 8;
    tx_only_cfg.cq_depth = 16;
    tx_only_cfg.packetization = 1;
    tx_only_cfg.receive = 0;
    rnic_cm_device* tx_only = rnic_cm_create(&prof, &tx_only_cfg);

    rnic_dpi_config dpi_tx_only_cfg{};
    std::memcpy(&dpi_tx_only_cfg, &tx_only_cfg, sizeof(dpi_tx_only_cfg));
    void* dpi_tx_only = rnic_dpi_create_preset("cx5_100g", &dpi_tx_only_cfg);

    // Endpoint with receive (packetization=1, receive=1).
    rnic_cm_config rx_cfg = tx_only_cfg;
    rx_cfg.receive = 1;
    rnic_cm_device* rx_dev = rnic_cm_create(&prof, &rx_cfg);
    rnic_dpi_config dpi_rx_cfg{};
    std::memcpy(&dpi_rx_cfg, &rx_cfg, sizeof(dpi_rx_cfg));
    void* dpi_rx_dev = rnic_dpi_create_preset("cx5_100g", &dpi_rx_cfg);

    // ABI v1 flow-extent endpoint (packetization=0, receive=0).
    rnic_cm_config abi1_cfg = tx_only_cfg;
    abi1_cfg.packetization = 0;
    rnic_cm_device* abi1_dev = rnic_cm_create(&prof, &abi1_cfg);

    if (!tx_only || !dpi_tx_only || !rx_dev || !dpi_rx_dev || !abi1_dev) {
        throw std::runtime_error("refusal fixture endpoints failed to create");
    }

    // R1: set_rx_refinements refused without receive pipeline.
    res["R1_set_rx_refinements_refused_without_receive_pipeline"] =
        (rnic_cm_set_rx_refinements(
             tx_only, RNIC_CM_RX_REFINE_ACK_MSN, 4u, 1000000ULL)
             == RNIC_CM_ERROR_UNSUPPORTED
         && rnic_dpi_set_rx_refinements(
                dpi_tx_only, RNIC_CM_RX_REFINE_ACK_MSN, 4u, 1000000ULL)
             == RNIC_CM_ERROR_UNSUPPORTED);

    // R2: invalid flags (> 15) or zero coalesce window rejected.
    res["R2_set_rx_refinements_invalid_flags_or_zero_coalesce_window_rejected"] =
        (rnic_cm_set_rx_refinements(rx_dev, 16u, 4u, 1000000ULL)
             == RNIC_CM_ERROR_ARGUMENT
         && rnic_cm_set_rx_refinements(
                rx_dev, RNIC_CM_RX_REFINE_ACK_COALESCING, 0u, 1000000ULL)
             == RNIC_CM_ERROR_ARGUMENT
         && rnic_dpi_set_rx_refinements(dpi_rx_dev, 31u, 4u, 1000000ULL)
             == RNIC_CM_ERROR_ARGUMENT
         && rnic_dpi_set_rx_refinements(
                dpi_rx_dev, RNIC_CM_RX_REFINE_ACK_COALESCING, 0u, 1000000ULL)
             == RNIC_CM_ERROR_ARGUMENT);

    // R3: post_recv refused without receive or zero qpn or zero count.
    std::uint64_t avail = 99;
    res["R3_post_recv_refused_without_receive_or_zero_qpn_or_zero_count"] =
        (rnic_cm_post_recv(tx_only, 51u, 4u) == RNIC_CM_ERROR_UNSUPPORTED
         && rnic_dpi_post_recv(dpi_tx_only, 51u, 4u)
             == RNIC_CM_ERROR_UNSUPPORTED
         && rnic_cm_rq_available(tx_only, 51u, &avail)
             == RNIC_CM_ERROR_UNSUPPORTED
         && rnic_cm_post_recv(rx_dev, 0u, 4u) == RNIC_CM_ERROR_ARGUMENT
         && rnic_cm_post_recv(rx_dev, 51u, 0u) == RNIC_CM_ERROR_ARGUMENT
         && rnic_dpi_post_recv(dpi_rx_dev, 0u, 4u) == RNIC_CM_ERROR_ARGUMENT
         && rnic_dpi_post_recv(dpi_rx_dev, 51u, 0u) == RNIC_CM_ERROR_ARGUMENT
         && rnic_cm_rq_available(rx_dev, 51u, &avail) == RNIC_CM_OK
         && avail == 0);

    // R4: rx_packet_opcode invalid opcode rejected without state mutation.
    rnic_cm_nic_counter_set before_r4{};
    rnic_cm_nic_counters(rx_dev, &before_r4);
    rnic_cm_packet bad_pkt{};
    bad_pkt.kind = RNIC_CM_PACKET_DATA;
    bad_pkt.service = RNIC_CM_SERVICE_RC;
    bad_pkt.qpn = 51;
    bad_pkt.destination = 2;
    bad_pkt.psn = 0;
    bad_pkt.payload_bytes = 256;
    bad_pkt.wire_bytes = 320;
    bad_pkt.last_of_message = 1;
    rnic_cm_rx_result bad_res{};
    rnic_dpi_packet dpi_bad_pkt{};
    std::memcpy(&dpi_bad_pkt, &bad_pkt, sizeof(dpi_bad_pkt));
    rnic_dpi_rx_result dpi_bad_res{};
    const bool r4_calls_rejected =
        (rnic_cm_rx_packet_opcode(rx_dev, &bad_pkt, 99u, 0, &bad_res)
             == RNIC_CM_ERROR_ARGUMENT
         && rnic_cm_rx_packet_opcode(
                rx_dev, &bad_pkt, RNIC_CM_OPCODE_UD_SEND, 0, &bad_res)
             == RNIC_CM_ERROR_ARGUMENT
         && rnic_dpi_rx_packet_opcode(
                dpi_rx_dev, &dpi_bad_pkt, 99u, 0, &dpi_bad_res)
             == RNIC_CM_ERROR_ARGUMENT
         && rnic_dpi_rx_packet_opcode(
                dpi_rx_dev,
                &dpi_bad_pkt,
                RNIC_CM_OPCODE_UD_SEND,
                0,
                &dpi_bad_res)
             == RNIC_CM_ERROR_ARGUMENT);
    rnic_cm_nic_counter_set after_r4{};
    rnic_cm_nic_counters(rx_dev, &after_r4);
    res["R4_rx_packet_opcode_invalid_opcode_rejected_without_state_mutation"] =
        (r4_calls_rejected
         && std::memcmp(&before_r4, &after_r4, sizeof(before_r4)) == 0);

    // R5: create with staged_dcqcn without congestion_control or invalid flag (> 1).
    rnic_cm_config bad_staged1 = rx_cfg;
    bad_staged1.congestion_control = 0;
    bad_staged1.staged_dcqcn = 1;
    rnic_cm_config bad_staged2 = rx_cfg;
    bad_staged2.congestion_control = 1;
    bad_staged2.staged_dcqcn = 2;
    rnic_dpi_config dpi_bad_staged{};
    std::memcpy(&dpi_bad_staged, &bad_staged1, sizeof(dpi_bad_staged));
    res["R5_create_with_staged_dcqcn_without_congestion_control_or_invalid_flag_refused"] =
        (rnic_cm_create(&prof, &bad_staged1) == nullptr
         && rnic_cm_create(&prof, &bad_staged2) == nullptr
         && rnic_dpi_create_preset("cx5_100g", &dpi_bad_staged) == nullptr);

    // R6: create with receive_refinements without receive or invalid bits (> 15).
    rnic_cm_config bad_ref1 = tx_only_cfg;
    bad_ref1.receive = 0;
    bad_ref1.receive_refinements = RNIC_CM_RX_REFINE_ACK_MSN;
    rnic_cm_config bad_ref2 = rx_cfg;
    bad_ref2.receive_refinements = 16u;
    rnic_dpi_config dpi_bad_ref{};
    std::memcpy(&dpi_bad_ref, &bad_ref2, sizeof(dpi_bad_ref));
    res["R6_create_with_receive_refinements_without_receive_or_invalid_bits_refused"] =
        (rnic_cm_create(&prof, &bad_ref1) == nullptr
         && rnic_cm_create(&prof, &bad_ref2) == nullptr
         && rnic_dpi_create_preset("cx5_100g", &dpi_bad_ref) == nullptr);

    // R7: unknown or null named counter rejected on C and DPI-C.
    std::uint64_t val = 123;
    res["R7_unknown_or_null_named_counter_rejected_on_c_and_dpi"] =
        (rnic_cm_counter(rx_dev, "unknown_counter", &val)
             == RNIC_CM_ERROR_ARGUMENT
         && rnic_cm_counter(rx_dev, "", &val) == RNIC_CM_ERROR_ARGUMENT
         && rnic_cm_counter(rx_dev, nullptr, &val) == RNIC_CM_ERROR_ARGUMENT
         && rnic_cm_counter(rx_dev, "posted_wqes", nullptr)
             == RNIC_CM_ERROR_ARGUMENT
         && rnic_dpi_counter_by_name(dpi_rx_dev, "unknown_counter", &val)
             == RNIC_CM_ERROR_ARGUMENT
         && rnic_dpi_counter_by_name(dpi_rx_dev, nullptr, &val)
             == RNIC_CM_ERROR_ARGUMENT
         && rnic_dpi_counter_by_name(dpi_rx_dev, "posted_wqes", nullptr)
             == RNIC_CM_ERROR_ARGUMENT
         && std::strlen(rnic_cm_counter_name(74u)) == 0
         && std::strlen(rnic_dpi_counter_name_at(74u)) == 0
         && val == 123);

    // R8: external event port mismatch, duplicate token retirement, and ECN mark refused.
    rnic_cm_wqe wqe{};
    wqe.wr_id = 1;
    wqe.destination = 2;
    wqe.payload_bytes = 1024;
    wqe.sge_count = 1;
    wqe.signaled = 1;
    std::uint64_t wid1 = 0;
    std::uint64_t wid2 = 0;
    rnic_cm_post(tx_only, &wqe, 0, &wid1);
    rnic_cm_post(abi1_dev, &wqe, 0, &wid2);
    rnic_cm_doorbell_batch db{};
    rnic_cm_doorbell(tx_only, 0, &db);
    rnic_cm_doorbell(abi1_dev, 0, &db);
    std::uint64_t ch = 0;
    rnic_cm_progress(tx_only, 5000000ULL, &ch);
    rnic_cm_progress(abi1_dev, 5000000ULL, &ch);
    rnic_cm_packet p_v2{};
    rnic_cm_packet p_v1{};
    std::size_t n_v2 = 0;
    std::size_t n_v1 = 0;
    rnic_cm_tx_next(tx_only, &p_v2, 1, &n_v2);
    rnic_cm_tx_next(abi1_dev, &p_v1, 1, &n_v1);

    rnic_cm_event_info ev_mismatch1{};
    ev_mismatch1.kind = RNIC_CM_EVENT_EXTENT_DELIVERED;
    ev_mismatch1.token = p_v2.token;
    const int rc_mis1 = rnic_cm_event(tx_only, &ev_mismatch1, 6000000ULL);

    rnic_cm_event_info ev_mismatch2{};
    ev_mismatch2.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
    ev_mismatch2.token = p_v1.token;
    const int rc_mis2 = rnic_cm_event(abi1_dev, &ev_mismatch2, 6000000ULL);

    rnic_cm_event_info ev_ecn{};
    ev_ecn.kind = RNIC_CM_EVENT_ECN_MARKED;
    ev_ecn.token = p_v2.token;
    const int rc_ecn = rnic_cm_event(tx_only, &ev_ecn, 6000000ULL);

    // Retire p_v1 cleanly once, then verify duplicate terminal is rejected.
    rnic_cm_event_info ev_v1_ok{};
    ev_v1_ok.kind = RNIC_CM_EVENT_EXTENT_DELIVERED;
    ev_v1_ok.token = p_v1.token;
    const int rc_v1_ok = rnic_cm_event(abi1_dev, &ev_v1_ok, 6000000ULL);
    const int rc_v1_dup = rnic_cm_event(abi1_dev, &ev_v1_ok, 6000000ULL);

    res["R8_external_event_port_mismatch_duplicate_token_and_ecn_mark_refused"] =
        (n_v2 == 1 && n_v1 == 1 && rc_mis1 == RNIC_CM_ERROR_ARGUMENT
         && rc_mis2 == RNIC_CM_ERROR_ARGUMENT
         && rc_ecn == RNIC_CM_ERROR_UNSUPPORTED && rc_v1_ok == RNIC_CM_OK
         && rc_v1_dup == RNIC_CM_ERROR_ARGUMENT);

    health.checkDevice(tx_only);
    health.checkDpi(dpi_tx_only);
    health.checkDevice(rx_dev);
    health.checkDpi(dpi_rx_dev);
    health.checkDevice(abi1_dev);

    rnic_cm_destroy(tx_only);
    rnic_dpi_destroy(dpi_tx_only);
    rnic_cm_destroy(rx_dev);
    rnic_dpi_destroy(dpi_rx_dev);
    rnic_cm_destroy(abi1_dev);
    return res;
}

std::uint64_t parseU64(const std::string& text, const char* name) {
    std::uint64_t v = 0;
    const auto r = std::from_chars(text.data(), text.data() + text.size(), v, 10);
    if (text.empty() || r.ec != std::errc{} || r.ptr != text.data() + text.size()) {
        throw std::invalid_argument(std::string("invalid integer for ") + name);
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode = "core";
        fs::path json_out;
        fs::path work_dir;
        fs::path repo_root;
        std::uint64_t b4_alpha = 500000ULL;
        std::uint64_t b4_bytes = 1048576ULL;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (i + 1 >= argc) {
                throw std::invalid_argument("missing value for " + arg);
            }
            const std::string val = argv[++i];
            if (arg == "--mode") {
                mode = val;
            } else if (arg == "--json-out") {
                json_out = val;
            } else if (arg == "--work-dir") {
                work_dir = val;
            } else if (arg == "--repo-root") {
                repo_root = val;
            } else if (arg == "--alpha-init-ppm") {
                b4_alpha = parseU64(val, "--alpha-init-ppm");
            } else if (arg == "--byte-reset-bytes") {
                b4_bytes = parseU64(val, "--byte-reset-bytes");
            } else {
                throw std::invalid_argument("unknown argument: " + arg);
            }
        }

        if (json_out.empty()) {
            throw std::invalid_argument("--json-out is required");
        }

        GlobalHealthTracker health;

        if (mode == "b4_cell") {
            const B4CellResult cell = runOneB4Cell(b4_alpha, b4_bytes, health);
            std::ofstream out(json_out, std::ios::binary | std::ios::trunc);
            out << std::fixed << std::setprecision(4)
                << "{\n"
                << "  \"alpha_init_ppm\": " << cell.alpha_init_ppm << ",\n"
                << "  \"byte_reset_bytes\": " << cell.byte_reset_bytes << ",\n"
                << "  \"pre_congestion_bps\": " << cell.pre_congestion_bps << ",\n"
                << "  \"first_cut30_ms\": " << cell.first_cut30_ms << ",\n"
                << "  \"last_cut_ms\": " << cell.last_cut_ms << ",\n"
                << "  \"recovery95_after_last_cut_ms\": "
                << cell.recovery95_after_last_cut_ms << ",\n"
                << "  \"total_cnps_handled\": " << cell.total_cnps_handled << ",\n"
                << "  \"max_recovery_stage\": " << cell.max_recovery_stage << ",\n"
                << "  \"health_ok\": " << (health.allHealthy() ? "true" : "false")
                << "\n}\n";
            return 0;
        }

        if (work_dir.empty() || repo_root.empty()) {
            throw std::invalid_argument("--work-dir and --repo-root are required");
        }
        fs::create_directories(work_dir);

        // G3: Native struct sizes and 74-counter C/DPI-C bijection.
        bool counter_bijection =
            (rnic_cm_counter_count() == 74u && rnic_dpi_counter_count() == 74u);
        for (std::uint32_t i = 0; i < 74u && counter_bijection; ++i) {
            const std::string cn = rnic_cm_counter_name(i);
            const std::string dn = rnic_dpi_counter_name_at(i);
            if (cn.empty() || cn != dn) {
                counter_bijection = false;
            }
        }
        const bool g3_native =
            counter_bijection
            && sizeof(rnic_cm_profile) == 368
            && sizeof(rnic_dpi_profile_params) == 304
            && sizeof(rnic_cm_config) == 80
            && sizeof(rnic_dpi_config) == 80
            && sizeof(rnic_cm_rx_result) == 48
            && sizeof(rnic_dpi_rx_result) == 48
            && sizeof(rnic_cm_counter_set) == 216
            && sizeof(rnic_dpi_counter_set) == 216
            && sizeof(rnic_cm_nic_counter_set) == 392
            && sizeof(rnic_dpi_nic_counter_set) == 392
            && sizeof(rnic_dpi_replay_options) == 80
            && sizeof(rnic_dpi_step_record) == 632;

        // G4: Preset SHA-256 digests unchanged.
        rnic_cm_profile cx5{};
        rnic_cm_profile cx7{};
        rnic_cm_profile_preset("cx5_100g", &cx5);
        rnic_cm_profile_preset("cx7_400g", &cx7);
        char cx5_sha[65]{};
        char cx7_sha[65]{};
        rnic_cm_profile_sha256(&cx5, cx5_sha, sizeof(cx5_sha));
        rnic_cm_profile_sha256(&cx7, cx7_sha, sizeof(cx7_sha));
        const bool g4_presets =
            (std::string(cx5_sha)
                 == simllm::rnic::rnicHwProfileSha256(
                     simllm::rnic::kConnectX5_100G)
             && std::string(cx7_sha)
                 == simllm::rnic::rnicHwProfileSha256(
                     simllm::rnic::kConnectX7_400G));

        const bool g6_doc = verifyDesignDocContract(repo_root);
        const E1Result e1 = runE1Oracle(health);
        const E2Result e2 = runE2Oracle(health);
        const E3Result e3 = runE3Oracle(health);
        const E4Result e4 = runE4Oracle(health);
        const E5Result e5 = runE5Oracle(health);
        const E6Result e6 = runE6Oracle(work_dir, health);
        const B2Result b2 = runB2Sweep(health);
        const B3Result b3 = runB3Sweep(health);
        const auto refusals = runRefusalControls(health);

        std::ofstream out(json_out, std::ios::binary | std::ios::trunc);
        out << "{\n";
        out << "  \"guards\": {\n"
            << "    \"G3_native_bijection\": " << (g3_native ? "true" : "false") << ",\n"
            << "    \"G4_preset_hashes_unchanged\": " << (g4_presets ? "true" : "false") << ",\n"
            << "    \"G4_cx5_sha256\": \"" << cx5_sha << "\",\n"
            << "    \"G4_cx7_sha256\": \"" << cx7_sha << "\",\n"
            << "    \"G5_core_health_ok\": " << (health.allHealthy() ? "true" : "false") << ",\n"
            << "    \"G5_endpoints_checked\": " << health.endpoints_checked << ",\n"
            << "    \"G6_design_doc_contract_ok\": " << (g6_doc ? "true" : "false") << "\n"
            << "  },\n";

        out << "  \"exact_oracles\": {\n"
            << "    \"E1_loss_burst_two_burst_and_span_rollover_oracle\": {\n"
            << "      \"two_burst_lost_packets\": " << e1.two_burst_lost_packets << ",\n"
            << "      \"two_burst_packet_seq_err\": " << e1.two_burst_packet_seq_err << ",\n"
            << "      \"two_burst_recovery_episodes\": " << e1.two_burst_recovery_episodes << ",\n"
            << "      \"span_rollover_packet_seq_err\": " << e1.span_rollover_packet_seq_err << "\n"
            << "    },\n"
            << "    \"E2_rx_write_requests_opcode_filtering_oracle\": {\n"
            << "      \"legacy_rx_write_requests\": " << e2.legacy_rx_write_requests << ",\n"
            << "      \"refined_rx_write_requests\": " << e2.refined_rx_write_requests << ",\n"
            << "      \"total_packets_delivered\": " << e2.total_packets_delivered << ",\n"
            << "      \"dpi_parity\": " << (e2.dpi_parity ? "true" : "false") << "\n"
            << "    },\n"
            << "    \"E3_ack_msn_aeth_progression_oracle\": {\n"
            << "      \"dpi_parity\": " << (e3.dpi_parity ? "true" : "false") << ",\n"
            << "      \"reply_psn_msn_pairs\": [";
        for (std::size_t i = 0; i < e3.pairs.size(); ++i) {
            if (i > 0) {
                out << ", ";
            }
            out << "[" << e3.pairs[i].first << ", " << e3.pairs[i].second << "]";
        }
        out << "]\n"
            << "    },\n"
            << "    \"E4_ack_coalescing_in_place_merge_and_timer_flush_oracle\": {\n"
            << "      \"first_merged_reply_psn\": " << e4.first_merged_reply_psn << ",\n"
            << "      \"first_merged_reply_msn\": " << e4.first_merged_reply_msn << ",\n"
            << "      \"flush_timestamp_ps\": " << e4.flush_timestamp_ps << ",\n"
            << "      \"second_merged_reply_psn\": " << e4.second_merged_reply_psn << ",\n"
            << "      \"second_merged_reply_msn\": " << e4.second_merged_reply_msn << ",\n"
            << "      \"total_tx_packets_phy\": " << e4.total_tx_packets_phy << ",\n"
            << "      \"total_tx_bytes_phy\": " << e4.total_tx_bytes_phy << ",\n"
            << "      \"suppressed_intermediate\": " << (e4.suppressed_intermediate ? "true" : "false") << ",\n"
            << "      \"dpi_parity\": " << (e4.dpi_parity ? "true" : "false") << "\n"
            << "    },\n"
            << "    \"E5_send_rq_consumption_and_rnr_nak_oracle\": {\n"
            << "      \"final_rx_write_requests\": " << e5.final_rx_write_requests << ",\n"
            << "      \"rnr_reply_psn\": " << e5.rnr_reply_psn << ",\n"
            << "      \"rnr_reply_msn\": " << e5.rnr_reply_msn << ",\n"
            << "      \"out_of_sequence\": " << e5.out_of_sequence << ",\n"
            << "      \"final_msn\": " << e5.final_msn << ",\n"
            << "      \"final_rq_available\": " << e5.final_rq_available << ",\n"
            << "      \"exact_intermediate\": " << (e5.exact_intermediate ? "true" : "false") << ",\n"
            << "      \"dpi_parity\": " << (e5.dpi_parity ? "true" : "false") << "\n"
            << "    },\n"
            << "    \"E6_staged_dcqcn_dual_gate_and_74_counter_dpi_replay_oracle\": {\n"
            << "      \"post_cut_target_bps\": " << e6.post_cut_target_bps << ",\n"
            << "      \"post_cut_current_bps\": " << e6.post_cut_current_bps << ",\n"
            << "      \"slow_restart_count\": " << e6.slow_restart_count << ",\n"
            << "      \"slow_restart_trans_count\": " << e6.slow_restart_trans_count << ",\n"
            << "      \"fast_recovery_rates_bps\": [";
        for (std::size_t i = 0; i < e6.fast_recovery_rates_bps.size(); ++i) {
            if (i > 0) {
                out << ", ";
            }
            out << e6.fast_recovery_rates_bps[i];
        }
        out << "],\n"
            << "      \"round10_additive_target_bps\": " << e6.round10_additive_target_bps << ",\n"
            << "      \"hyper_round11_target_bps\": " << e6.hyper_round11_target_bps << ",\n"
            << "      \"hyper_round12_target_bps\": " << e6.hyper_round12_target_bps << ",\n"
            << "      \"first_diff_line\": " << e6.first_diff_line << ",\n"
            << "      \"total_named_counters\": " << e6.total_named_counters << ",\n"
            << "      \"single_gate_holds_verified\": " << (e6.single_gate_holds_verified ? "true" : "false") << ",\n"
            << "      \"replay_ok\": " << (e6.replay_ok ? "true" : "false") << "\n"
            << "    }\n"
            << "  },\n";

        out << "  \"behavioral_core\": {\n"
            << "    \"B2_ack_coalescing_window_and_inter_arrival_spacing_sweep\": {\n"
            << "      \"coalesce_windows\": [1, 2, 4, 8],\n"
            << "      \"inter_packet_gaps_ps\": [250000, 3000000],\n"
            << "      \"sub_hold_emitted_acks\": [";
        for (std::size_t i = 0; i < b2.sub_hold_emitted_acks.size(); ++i) {
            if (i > 0) {
                out << ", ";
            }
            out << b2.sub_hold_emitted_acks[i];
        }
        out << "],\n"
            << "      \"super_hold_emitted_acks\": [";
        for (std::size_t i = 0; i < b2.super_hold_emitted_acks.size(); ++i) {
            if (i > 0) {
                out << ", ";
            }
            out << b2.super_hold_emitted_acks[i];
        }
        out << "],\n"
            << "      \"final_reply_psn\": " << b2.final_reply_psn << ",\n"
            << "      \"final_reply_msn\": " << b2.final_reply_msn << ",\n"
            << "      \"all_invariants_ok\": " << (b2.all_invariants_ok ? "true" : "false") << "\n"
            << "    },\n"
            << "    \"B3_responder_rq_credit_and_opcode_mix_sweep\": {\n"
            << "      \"posted_rq_credits\": [0, 4, 8, 16],\n"
            << "      \"write_shares_percent\": [0, 50, 100],\n"
            << "      \"out_of_sequence\": " << b3.max_out_of_sequence << ",\n"
            << "      \"write_only_batch_rnr_naks_at_zero_rq\": "
            << b3.write_only_batch_rnr_naks_at_zero_rq << ",\n"
            << "      \"all_cells_exact\": " << (b3.all_cells_exact ? "true" : "false") << "\n"
            << "    }\n"
            << "  },\n";

        out << "  \"refusal_controls\": {\n";
        std::size_t r_idx = 0;
        for (const auto& kv : refusals) {
            out << "    \"" << kv.first << "\": " << (kv.second ? "true" : "false")
                << (++r_idx < refusals.size() ? ",\n" : "\n");
        }
        out << "  }\n";
        out << "}\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "simllm_rnic_cmodel_loss_rx_dcqcn_probe error: "
                  << ex.what() << '\n';
        return 1;
    }
}
