// Study probe for BACK-55 (C-facade control events under trace determinism)
// and BACK-56 (multi-QP per-NIC transmit pacer arbitration and rx_pps_per_nic
// evidence-class restatement). Emits one deterministic JSON object to stdout.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

#include "simllm/rnic/rnic_cmodel_c.h"
#include "simllm/rnic/rnic_hw_profile.h"

namespace {

constexpr std::uint64_t kPsPerSec = 1000000000000ULL;

std::string joinPath(const std::string& base, const char* leaf) {
    return (std::filesystem::path(base) / leaf).string();
}

std::string readBytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("failed to open trace file");
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

// Shared physical uplink wire across QPs of one sender NIC: serializes wire
// bytes at `link_bps` with exact rational remainder and returns ABI v2 packet
// events (`TX_FINISHED`, `RX_ARRIVED`, `DELIVERED`) to the owning QP slot.
class SharedUplinkWire {
public:
    struct PendingEvent {
        std::size_t qp_slot{0};
        rnic_cm_event_info event{};
    };

    SharedUplinkWire(std::uint64_t link_bps, std::uint64_t one_way_ps)
        : link_bps_(link_bps), one_way_ps_(one_way_ps) {
        if (link_bps_ == 0) {
            throw std::invalid_argument("wire requires positive link_bps");
        }
    }

    std::uint64_t accept(std::size_t qp_slot, const rnic_cm_packet& pkt) {
        const std::uint64_t start = std::max(pkt.issued_at_ps, free_at_ps_);
        const std::uint64_t finish = start + serialize(pkt.wire_bytes * 8);
        free_at_ps_ = finish;
        schedule(finish, qp_slot, pkt.token, RNIC_CM_EVENT_PACKET_TX_FINISHED);
        const std::uint64_t arrived = finish + one_way_ps_;
        schedule(arrived, qp_slot, pkt.token, RNIC_CM_EVENT_PACKET_RX_ARRIVED);
        schedule(
            finish + 2 * one_way_ps_,
            qp_slot,
            pkt.token,
            RNIC_CM_EVENT_PACKET_DELIVERED);
        return arrived;
    }

    std::optional<std::uint64_t> nextEventTime() const {
        if (pending_.empty()) {
            return std::nullopt;
        }
        return pending_.begin()->first.first;
    }

    std::vector<std::pair<std::uint64_t, PendingEvent>> takeDue(
        std::uint64_t now_ps) {
        std::vector<std::pair<std::uint64_t, PendingEvent>> out;
        while (!pending_.empty() && pending_.begin()->first.first <= now_ps) {
            out.emplace_back(
                pending_.begin()->first.first, pending_.begin()->second);
            pending_.erase(pending_.begin());
        }
        return out;
    }

private:
    std::uint64_t serialize(std::uint64_t bits) {
        const std::uint64_t num = bits * kPsPerSec + rem_;
        rem_ = num % link_bps_;
        return num / link_bps_;
    }

    void schedule(
        std::uint64_t when_ps,
        std::size_t qp_slot,
        std::uint64_t token,
        std::uint32_t kind) {
        PendingEvent pe;
        pe.qp_slot = qp_slot;
        std::memset(&pe.event, 0, sizeof(pe.event));
        pe.event.kind = kind;
        pe.event.token = token;
        pending_.emplace(std::make_pair(when_ps, seq_++), pe);
    }

    std::uint64_t link_bps_;
    std::uint64_t one_way_ps_;
    std::uint64_t free_at_ps_{0};
    std::uint64_t rem_{0};
    std::uint64_t seq_{1};
    std::map<std::pair<std::uint64_t, std::uint64_t>, PendingEvent> pending_;
};

struct EmittedPacketRecord {
    std::size_t qp_slot{0};
    std::uint64_t issued_at_ps{0};
    std::uint64_t arrived_at_ps{0};
    std::uint64_t payload_bytes{0};
    std::uint64_t wire_bytes{0};
    std::uint32_t psn{0};
};

struct MultiQpTxRun {
    std::size_t qps{0};
    std::uint64_t total_posted{0};
    std::uint64_t total_completions{0};
    std::uint64_t total_errors{0};
    std::uint64_t total_packets{0};
    std::uint64_t total_payload_bytes{0};
    std::uint64_t total_wire_bytes{0};
    std::uint64_t late_releases{0};
    std::uint64_t first_packet_ps{0};
    std::uint64_t last_packet_ps{0};
    bool strict_round_robin{true};
    std::vector<std::uint64_t> per_qp_packets;
    std::vector<std::uint64_t> per_qp_first_ps;
    std::vector<std::uint64_t> per_qp_last_ps;
    std::vector<std::vector<std::uint64_t>> per_qp_packet_ps;
    std::vector<EmittedPacketRecord> all_packets;
    std::vector<std::string> traces;
    rnic_cm_nic_pacer_counters pacer_counters{};
};

MultiQpTxRun runMultiQpTx(
    const rnic_cm_profile& profile,
    const std::vector<std::uint64_t>& messages_per_qp,
    std::uint64_t size_bytes,
    std::uint64_t depth,
    bool use_shared_nic_pacer,
    std::uint8_t static_queue_pairs_per_port,
    bool reverse_poll_order,
    const std::string& trace_prefix,
    bool congestion_control = false,
    std::uint64_t qp0_initial_cnps = 0,
    std::uint64_t stop_posting_at_ps = 0,
    std::uint64_t* out_qp0_rate_after_cnps = nullptr) {
    const std::size_t qps = messages_per_qp.size();
    rnic_cm_nic_pacer* pacer = nullptr;
    if (use_shared_nic_pacer) {
        pacer = rnic_cm_nic_pacer_create(&profile);
        if (pacer == nullptr) {
            throw std::runtime_error("failed to create shared NIC pacer");
        }
    }

    std::vector<rnic_cm_device*> handles(qps, nullptr);
    MultiQpTxRun out;
    out.qps = qps;
    out.per_qp_packets.assign(qps, 0);
    out.per_qp_first_ps.assign(qps, 0);
    out.per_qp_last_ps.assign(qps, 0);
    out.per_qp_packet_ps.resize(qps);

    try {
        for (std::size_t q = 0; q < qps; ++q) {
            rnic_cm_config cfg;
            std::memset(&cfg, 0, sizeof(cfg));
            cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
            cfg.qpn = static_cast<std::uint32_t>(q + 1);
            cfg.source = 1;
            cfg.policy_context_token = static_cast<std::uint64_t>(q + 1);
            cfg.sq_depth = depth;
            cfg.cq_depth = depth * 2;
            cfg.packetization = 1;
            cfg.trace_enabled = trace_prefix.empty() ? 0u : 1u;
            cfg.receive = congestion_control ? 1u : 0u;
            cfg.congestion_control = congestion_control ? 1u : 0u;
            cfg.queue_pairs_per_port = static_queue_pairs_per_port;
            cfg.max_inflight_wqes = depth;
            handles[q] = use_shared_nic_pacer
                ? rnic_cm_create_on_nic(&profile, &cfg, pacer)
                : rnic_cm_create(&profile, &cfg);
            if (handles[q] == nullptr) {
                throw std::runtime_error("failed to construct QP endpoint");
            }
        }

        if (congestion_control && qp0_initial_cnps > 0) {
            rnic_cm_event_info cnp{};
            cnp.kind = RNIC_CM_EVENT_CNP_RECEIVED;
            for (std::uint64_t i = 0; i < qp0_initial_cnps; ++i) {
                if (rnic_cm_event(handles[0], &cnp, 0) != RNIC_CM_OK) {
                    throw std::runtime_error("CNP delivery to QP 0 failed");
                }
            }
            if (out_qp0_rate_after_cnps != nullptr) {
                rnic_cm_nic_counter_set nic{};
                rnic_cm_nic_counters(handles[0], &nic);
                *out_qp0_rate_after_cnps = nic.rp_current_rate_bps;
            }
        }

        SharedUplinkWire wire(
            profile.link_bps, profile.wire_round_trip_floor_ps / 2);
        std::vector<std::uint64_t> posted(qps, 0);
        std::vector<std::uint64_t> completed(qps, 0);
        std::vector<std::uint64_t> outstanding(qps, 0);
        std::vector<rnic_cm_packet> pkt_buf(128);
        std::vector<rnic_cm_cqe> cqe_buf(128);

        std::uint64_t now_ps = 0;
        std::uint64_t guard = 0;
        for (;;) {
            if (++guard > 50000000ULL) {
                throw std::runtime_error("multi-QP simulation did not converge");
            }
            for (const auto& due : wire.takeDue(now_ps)) {
                if (rnic_cm_event(
                        handles[due.second.qp_slot], &due.second.event, due.first)
                    != RNIC_CM_OK) {
                    throw std::runtime_error("wire event rejected");
                }
            }

            const bool allow_posting =
                (stop_posting_at_ps == 0 || now_ps < stop_posting_at_ps);
            for (std::size_t step_i = 0; step_i < qps; ++step_i) {
                const std::size_t q =
                    reverse_poll_order ? (qps - 1 - step_i) : step_i;
                bool any_posted = false;
                while (allow_posting && posted[q] < messages_per_qp[q]
                       && outstanding[q] < depth) {
                    rnic_cm_wqe wqe{};
                    wqe.wr_id = posted[q] + 1;
                    wqe.destination = 2;
                    wqe.payload_bytes = size_bytes;
                    wqe.sge_count = 1;
                    wqe.signaled = 1;
                    std::uint64_t wqe_id = 0;
                    const int st = rnic_cm_post(handles[q], &wqe, now_ps, &wqe_id);
                    if (st == RNIC_CM_ERROR_SQ_FULL) {
                        break;
                    }
                    if (st != RNIC_CM_OK) {
                        throw std::runtime_error("post failed");
                    }
                    ++posted[q];
                    ++outstanding[q];
                    ++out.total_posted;
                    any_posted = true;
                }
                if (any_posted) {
                    rnic_cm_doorbell_batch db{};
                    if (rnic_cm_doorbell(handles[q], now_ps, &db) != RNIC_CM_OK) {
                        throw std::runtime_error("doorbell failed");
                    }
                }
                std::uint64_t ch = 0;
                if (rnic_cm_progress(handles[q], now_ps, &ch) != RNIC_CM_OK) {
                    throw std::runtime_error("progress failed");
                }
            }

            // Drain emitted packets in canonical QP order into a timestamp-sorted
            // batch before feeding the physical uplink serializer so uplink wire
            // ordering depends solely on issued_at_ps (and QPN tie-break), never
            // on caller progress loop direction.
            std::vector<std::pair<std::size_t, rnic_cm_packet>> batch;
            for (std::size_t q = 0; q < qps; ++q) {
                std::size_t cnt = 0;
                do {
                    if (rnic_cm_tx_next(
                            handles[q], pkt_buf.data(), pkt_buf.size(), &cnt)
                        != RNIC_CM_OK) {
                        throw std::runtime_error("tx_next failed");
                    }
                    for (std::size_t i = 0; i < cnt; ++i) {
                        batch.emplace_back(q, pkt_buf[i]);
                    }
                } while (cnt == pkt_buf.size());
            }
            std::sort(
                batch.begin(),
                batch.end(),
                [](const auto& a, const auto& b) {
                    if (a.second.issued_at_ps != b.second.issued_at_ps) {
                        return a.second.issued_at_ps < b.second.issued_at_ps;
                    }
                    return a.first < b.first;
                });
            for (const auto& item : batch) {
                const std::size_t q = item.first;
                const rnic_cm_packet& pkt = item.second;
                const std::uint64_t arrived_ps = wire.accept(q, pkt);
                if (out.total_packets == 0) {
                    out.first_packet_ps = pkt.issued_at_ps;
                }
                out.last_packet_ps = pkt.issued_at_ps;
                if (out.all_packets.size() % qps != q) {
                    out.strict_round_robin = false;
                }
                if (out.per_qp_packets[q] == 0) {
                    out.per_qp_first_ps[q] = pkt.issued_at_ps;
                }
                out.per_qp_last_ps[q] = pkt.issued_at_ps;
                ++out.per_qp_packets[q];
                out.per_qp_packet_ps[q].push_back(pkt.issued_at_ps);
                ++out.total_packets;
                out.all_packets.push_back(EmittedPacketRecord{
                    q,
                    pkt.issued_at_ps,
                    arrived_ps,
                    pkt.payload_bytes,
                    pkt.wire_bytes,
                    pkt.psn});
            }

            for (std::size_t step_i = 0; step_i < qps; ++step_i) {
                const std::size_t q =
                    reverse_poll_order ? (qps - 1 - step_i) : step_i;
                std::size_t polled = 0;
                do {
                    if (rnic_cm_poll(
                            handles[q],
                            cqe_buf.data(),
                            cqe_buf.size(),
                            now_ps,
                            &polled)
                        != RNIC_CM_OK) {
                        throw std::runtime_error("poll failed");
                    }
                    for (std::size_t i = 0; i < polled; ++i) {
                        if (cqe_buf[i].status == RNIC_CM_COMPLETION_SUCCESS) {
                            ++completed[q];
                            ++out.total_completions;
                        } else {
                            ++out.total_errors;
                        }
                        --outstanding[q];
                    }
                } while (polled == cqe_buf.size());
            }

            bool all_done = true;
            for (std::size_t q = 0; q < qps; ++q) {
                const std::uint64_t target = allow_posting
                    ? messages_per_qp[q]
                    : posted[q];
                if (completed[q] < target || outstanding[q] != 0) {
                    all_done = false;
                }
            }
            if (all_done && !wire.nextEventTime().has_value()) {
                break;
            }

            std::optional<std::uint64_t> next = wire.nextEventTime();
            const auto consider = [&next](std::uint64_t t) {
                if (!next.has_value() || t < *next) {
                    next = t;
                }
            };
            for (std::size_t q = 0; q < qps; ++q) {
                std::uint64_t dev_next = 0;
                if (rnic_cm_next_event_ps(handles[q], &dev_next) == RNIC_CM_OK) {
                    consider(dev_next);
                }
            }
            if (stop_posting_at_ps != 0 && now_ps < stop_posting_at_ps) {
                consider(stop_posting_at_ps);
            }
            if (!next.has_value()) {
                bool can_post_more = false;
                if (allow_posting) {
                    for (std::size_t q = 0; q < qps; ++q) {
                        if (posted[q] < messages_per_qp[q]
                            && outstanding[q] < depth) {
                            can_post_more = true;
                        }
                    }
                }
                if (can_post_more) {
                    continue;
                }
                break;
            }
            now_ps = std::max(now_ps, *next);
        }

        for (std::size_t q = 0; q < qps; ++q) {
            rnic_cm_counter_set cnt{};
            rnic_cm_counters(handles[q], &cnt);
            out.total_payload_bytes += cnt.tx_payload_bytes;
            out.total_wire_bytes += cnt.tx_wire_bytes;
            out.late_releases += cnt.tx_late_releases;
            if (!trace_prefix.empty()) {
                const std::string path =
                    trace_prefix + ".qp" + std::to_string(q) + ".trace";
                if (rnic_cm_trace(handles[q], path.c_str()) != RNIC_CM_OK) {
                    throw std::runtime_error("trace write failed");
                }
                out.traces.push_back(readBytes(path));
            }
        }
        if (pacer != nullptr) {
            rnic_cm_nic_pacer_read_counters(pacer, &out.pacer_counters);
        }
    } catch (...) {
        for (rnic_cm_device* h : handles) {
            rnic_cm_destroy(h);
        }
        rnic_cm_nic_pacer_destroy(pacer);
        throw;
    }

    for (rnic_cm_device* h : handles) {
        rnic_cm_destroy(h);
    }
    rnic_cm_nic_pacer_destroy(pacer);
    return out;
}

struct SingleBurstRun {
    std::vector<std::uint64_t> packet_ps;
    std::uint64_t late_releases{0};
    std::uint64_t completions{0};
    std::uint64_t errors{0};
    rnic_cm_nic_counter_set nic{};
    std::string trace;
};

SingleBurstRun runControlBurst(
    const rnic_cm_profile& profile,
    bool congestion_control,
    std::uint64_t post_at_ps,
    std::uint64_t payload_bytes,
    const std::string& trace_path,
    int mode,
    std::uint64_t param_a = 0,
    std::uint64_t param_b = 0) {
    // mode 0: RNIC_CM_EVENT_RATE_UPDATED at post_at_ps with token=param_a
    // mode 1: RNIC_CM_EVENT_PFC_PAUSED at param_a (dur=5,000,000), optional RESUMED at param_b
    // mode 2: RNIC_CM_EVENT_CNP_RECEIVED at post_at_ps
    // mode 3: RNIC_CM_PACKET_CNP via rnic_cm_rx_packet at post_at_ps
    // mode 4: RNIC_CM_PACKET_PFC via rnic_cm_rx_packet at param_a (dur=5,000,000), resume at param_b
    rnic_cm_config cfg{};
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 9;
    cfg.source = 1;
    cfg.policy_context_token = 9;
    cfg.sq_depth = 16;
    cfg.cq_depth = 32;
    cfg.packetization = 1;
    cfg.trace_enabled = trace_path.empty() ? 0u : 1u;
    cfg.receive = 1;
    cfg.congestion_control = congestion_control ? 1u : 0u;
    cfg.max_inflight_wqes = 16;

    rnic_cm_device* dev = rnic_cm_create(&profile, &cfg);
    if (dev == nullptr) {
        throw std::runtime_error("control burst endpoint creation failed");
    }

    SingleBurstRun run;
    try {
        if (mode == 0) {
            rnic_cm_event_info ev{};
            ev.kind = RNIC_CM_EVENT_RATE_UPDATED;
            ev.token = param_a;
            if (rnic_cm_event(dev, &ev, post_at_ps) != RNIC_CM_OK) {
                throw std::runtime_error("rate update failed");
            }
        } else if (mode == 2) {
            rnic_cm_event_info ev{};
            ev.kind = RNIC_CM_EVENT_CNP_RECEIVED;
            if (rnic_cm_event(dev, &ev, post_at_ps) != RNIC_CM_OK) {
                throw std::runtime_error("CNP event failed");
            }
        } else if (mode == 3) {
            rnic_cm_packet pkt{};
            pkt.qpn = 9;
            pkt.kind = RNIC_CM_PACKET_CNP;
            rnic_cm_rx_result res{};
            if (rnic_cm_rx_packet(dev, &pkt, post_at_ps, &res) != RNIC_CM_OK) {
                throw std::runtime_error("CNP packet failed");
            }
        }

        rnic_cm_wqe wqe{};
        wqe.wr_id = 1;
        wqe.destination = 2;
        wqe.payload_bytes = payload_bytes;
        wqe.sge_count = 1;
        wqe.signaled = 1;
        std::uint64_t wqe_id = 0;
        rnic_cm_doorbell_batch db{};
        if (rnic_cm_post(dev, &wqe, post_at_ps, &wqe_id) != RNIC_CM_OK
            || rnic_cm_doorbell(dev, post_at_ps, &db) != RNIC_CM_OK) {
            throw std::runtime_error("control burst post/doorbell failed");
        }

        SharedUplinkWire wire(
            profile.link_bps, profile.wire_round_trip_floor_ps / 2);
        bool pause_sent = false;
        bool resume_sent = (param_b == 0);
        std::uint64_t now_ps = post_at_ps;
        std::vector<rnic_cm_packet> pkts(32);
        std::vector<rnic_cm_cqe> cqes(32);

        while (run.completions + run.errors < 1) {
            for (const auto& due : wire.takeDue(now_ps)) {
                if (rnic_cm_event(dev, &due.second.event, due.first)
                    != RNIC_CM_OK) {
                    throw std::runtime_error("wire event failed");
                }
            }
            if ((mode == 1 || mode == 4) && !pause_sent && now_ps >= param_a) {
                pause_sent = true;
                if (mode == 1) {
                    rnic_cm_event_info ev{};
                    ev.kind = RNIC_CM_EVENT_PFC_PAUSED;
                    ev.token = 5000000ULL;
                    if (rnic_cm_event(dev, &ev, param_a) != RNIC_CM_OK) {
                        throw std::runtime_error("PFC pause event failed");
                    }
                } else {
                    rnic_cm_packet p{};
                    p.qpn = 9;
                    p.kind = RNIC_CM_PACKET_PFC;
                    p.payload_bytes = 5000000ULL;
                    if (rnic_cm_rx_packet(dev, &p, param_a, nullptr)
                        != RNIC_CM_OK) {
                        throw std::runtime_error("PFC pause packet failed");
                    }
                }
            }
            if ((mode == 1 || mode == 4) && !resume_sent && now_ps >= param_b) {
                resume_sent = true;
                if (mode == 1) {
                    rnic_cm_event_info ev{};
                    ev.kind = RNIC_CM_EVENT_PFC_RESUMED;
                    ev.token = 0;
                    if (rnic_cm_event(dev, &ev, param_b) != RNIC_CM_OK) {
                        throw std::runtime_error("PFC resume event failed");
                    }
                } else {
                    rnic_cm_packet p{};
                    p.qpn = 9;
                    p.kind = RNIC_CM_PACKET_PFC;
                    p.payload_bytes = 0;
                    if (rnic_cm_rx_packet(dev, &p, param_b, nullptr)
                        != RNIC_CM_OK) {
                        throw std::runtime_error("PFC resume packet failed");
                    }
                }
            }

            std::uint64_t ch = 0;
            if (rnic_cm_progress(dev, now_ps, &ch) != RNIC_CM_OK) {
                throw std::runtime_error("control burst progress failed");
            }
            std::size_t cnt = 0;
            rnic_cm_tx_next(dev, pkts.data(), pkts.size(), &cnt);
            for (std::size_t i = 0; i < cnt; ++i) {
                run.packet_ps.push_back(pkts[i].issued_at_ps);
                wire.accept(0, pkts[i]);
            }
            std::size_t polled = 0;
            rnic_cm_poll(dev, cqes.data(), cqes.size(), now_ps, &polled);
            for (std::size_t i = 0; i < polled; ++i) {
                if (cqes[i].status == RNIC_CM_COMPLETION_SUCCESS) {
                    ++run.completions;
                } else {
                    ++run.errors;
                }
            }
            if (run.completions + run.errors >= 1) {
                break;
            }
            std::optional<std::uint64_t> next = wire.nextEventTime();
            const auto consider = [&next](std::uint64_t t) {
                if (!next.has_value() || t < *next) {
                    next = t;
                }
            };
            std::uint64_t dev_next = 0;
            if (rnic_cm_next_event_ps(dev, &dev_next) == RNIC_CM_OK) {
                consider(dev_next);
            }
            if ((mode == 1 || mode == 4) && !pause_sent && param_a > now_ps) {
                consider(param_a);
            }
            if ((mode == 1 || mode == 4) && !resume_sent && param_b > now_ps) {
                consider(param_b);
            }
            if (!next.has_value()) {
                throw std::runtime_error("control burst stalled");
            }
            now_ps = std::max(now_ps, *next);
        }

        rnic_cm_counter_set cnt{};
        rnic_cm_counters(dev, &cnt);
        run.late_releases = cnt.tx_late_releases;
        rnic_cm_nic_counters(dev, &run.nic);
        if (!trace_path.empty()) {
            rnic_cm_trace(dev, trace_path.c_str());
            run.trace = readBytes(trace_path);
        }
    } catch (...) {
        rnic_cm_destroy(dev);
        throw;
    }
    rnic_cm_destroy(dev);
    return run;
}

void printU64Array(const std::vector<std::uint64_t>& vals) {
    std::cout << "[";
    for (std::size_t i = 0; i < vals.size(); ++i) {
        if (i > 0) {
            std::cout << ",";
        }
        std::cout << vals[i];
    }
    std::cout << "]";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            std::cerr << "usage: simllm_rnic_nic_pacer_control_probe <scratch-dir>\n";
            return 2;
        }
        const std::string scratch = argv[1];

        rnic_cm_profile cx5{};
        rnic_cm_profile cx7{};
        if (rnic_cm_profile_preset("cx5_100g", &cx5) != RNIC_CM_OK
            || rnic_cm_profile_preset("cx7_400g", &cx7) != RNIC_CM_OK) {
            throw std::runtime_error("failed to load presets");
        }

        // E1: profile JSON evidence restatement and SHA-256 parity.
        const std::string cx5_json =
            simllm::rnic::renderRnicHwProfileJson(simllm::rnic::kConnectX5_100G);
        const std::string cx7_json =
            simllm::rnic::renderRnicHwProfileJson(simllm::rnic::kConnectX7_400G);
        char cx5_sha_c[65]{};
        char cx7_sha_c[65]{};
        rnic_cm_profile_sha256(&cx5, cx5_sha_c, sizeof(cx5_sha_c));
        rnic_cm_profile_sha256(&cx7, cx7_sha_c, sizeof(cx7_sha_c));
        const std::string cx5_sha_native =
            simllm::rnic::rnicHwProfileSha256(simllm::rnic::kConnectX5_100G);
        const std::string cx7_sha_native =
            simllm::rnic::rnicHwProfileSha256(simllm::rnic::kConnectX7_400G);
        const bool e1_sha_ok =
            (std::string(cx5_sha_c) == cx5_sha_native)
            && (std::string(cx7_sha_c) == cx7_sha_native)
            && (cx5_sha_native != cx7_sha_native);

        // G5: 1-QP shared vs unshared byte identity.
        const MultiQpTxRun g5_unshared = runMultiQpTx(
            cx5, {64}, 8192, 16, false, 0, false, joinPath(scratch, "g5_unshared"));
        const MultiQpTxRun g5_shared = runMultiQpTx(
            cx5, {64}, 8192, 16, true, 0, false, joinPath(scratch, "g5_shared"));
        const bool g5_single_qp_identical =
            (g5_unshared.per_qp_packet_ps == g5_shared.per_qp_packet_ps)
            && (g5_unshared.total_payload_bytes == g5_shared.total_payload_bytes)
            && (g5_unshared.total_wire_bytes == g5_shared.total_wire_bytes)
            && (g5_unshared.late_releases == 0 && g5_shared.late_releases == 0)
            && (g5_unshared.traces.size() == 1
                && g5_unshared.traces == g5_shared.traces);

        // E2: RNIC_CM_EVENT_RATE_UPDATED exact 20 Gb/s spacing + trace determinism.
        const SingleBurstRun e2_a = runControlBurst(
            cx5, true, 1000, 32768, joinPath(scratch, "e2_a.trace"), 0, 20000000000ULL);
        const SingleBurstRun e2_b = runControlBurst(
            cx5, true, 1000, 32768, joinPath(scratch, "e2_b.trace"), 0, 20000000000ULL);

        // E3: PFC_PAUSED + PFC_RESUMED and timed expiry on pfc_enabled=1 profile.
        rnic_cm_profile pfc_prof = cx5;
        pfc_prof.pfc_enabled = 1;
        const SingleBurstRun e3_res_a = runControlBurst(
            pfc_prof,
            false,
            0,
            32768,
            joinPath(scratch, "e3_a.trace"),
            1,
            2800000ULL,
            5000000ULL);
        const SingleBurstRun e3_res_b = runControlBurst(
            pfc_prof,
            false,
            0,
            32768,
            joinPath(scratch, "e3_b.trace"),
            1,
            2800000ULL,
            5000000ULL);
        const SingleBurstRun e3_exp = runControlBurst(
            pfc_prof, false, 0, 32768, "", 1, 2800000ULL, 0);

        // E4: rnic_cm_rx_packet CNP and PFC control frames match rnic_cm_event.
        const SingleBurstRun e4_ev_cnp =
            runControlBurst(cx5, true, 1000, 32768, "", 2);
        const SingleBurstRun e4_rx_cnp_a = runControlBurst(
            cx5, true, 1000, 32768, joinPath(scratch, "e4_cnp_a.trace"), 3);
        const SingleBurstRun e4_rx_cnp_b = runControlBurst(
            cx5, true, 1000, 32768, joinPath(scratch, "e4_cnp_b.trace"), 3);
        const SingleBurstRun e4_rx_pfc_a = runControlBurst(
            pfc_prof,
            false,
            0,
            32768,
            joinPath(scratch, "e4_pfc_a.trace"),
            4,
            2800000ULL,
            5000000ULL);
        const SingleBurstRun e4_rx_pfc_b = runControlBurst(
            pfc_prof,
            false,
            0,
            32768,
            joinPath(scratch, "e4_pfc_b.trace"),
            4,
            2800000ULL,
            5000000ULL);

        // B1 & E5: 512 B sweep over qps in {1, 2, 4, 5, 8} on cx5_100g.
        const std::vector<std::size_t> b1_qps{1, 2, 4, 5, 8};
        std::vector<MultiQpTxRun> b1_runs;
        MultiQpTxRun e5_rev;
        MultiQpTxRun e5_rep;
        for (std::size_t n : b1_qps) {
            const std::vector<std::uint64_t> counts(n, 1000);
            const std::string tp =
                (n == 5) ? joinPath(scratch, "e5_fwd") : std::string();
            b1_runs.push_back(
                runMultiQpTx(cx5, counts, 512, 64, true, 0, false, tp));
            if (n == 5) {
                e5_rev = runMultiQpTx(
                    cx5, counts, 512, 64, true, 0, true, joinPath(scratch, "e5_rev"));
                e5_rep = runMultiQpTx(
                    cx5, counts, 512, 64, true, 0, false, joinPath(scratch, "e5_rep"));
            }
        }

        // B2: 4-QP 4096 B equal-load fair split + idle capacity borrowing vs static stand-in.
        const MultiQpTxRun b2_equal =
            runMultiQpTx(cx5, {512, 512, 512, 512}, 4096, 64, true, 0, false, "");
        const MultiQpTxRun b2_borrow_shared =
            runMultiQpTx(cx5, {1024, 128, 128, 128}, 4096, 64, true, 0, false, "");
        const MultiQpTxRun b2_borrow_static =
            runMultiQpTx(cx5, {1024, 128, 128, 128}, 4096, 64, false, 4, false, "");

        const double b2_eq_agg_bps =
            static_cast<double>((b2_equal.total_packets - 1) * 4096ULL * 8ULL)
            * static_cast<double>(kPsPerSec)
            / static_cast<double>(b2_equal.last_packet_ps - b2_equal.first_packet_ps);
        std::vector<double> b2_eq_per_qp_bps(4, 0.0);
        for (std::size_t q = 0; q < 4; ++q) {
            b2_eq_per_qp_bps[q] =
                static_cast<double>((b2_equal.per_qp_packets[q] - 1) * 4096ULL * 8ULL)
                * static_cast<double>(kPsPerSec)
                / static_cast<double>(
                    b2_equal.per_qp_last_ps[q] - b2_equal.per_qp_first_ps[q]);
        }
        const auto& sh_qp0 = b2_borrow_shared.per_qp_packet_ps[0];
        const auto& st_qp0 = b2_borrow_static.per_qp_packet_ps[0];
        const double b2_shared_tail_bps =
            static_cast<double>(511ULL * 4096ULL * 8ULL)
            * static_cast<double>(kPsPerSec)
            / static_cast<double>(sh_qp0.at(1023) - sh_qp0.at(512));
        const double b2_static_tail_bps =
            static_cast<double>(511ULL * 4096ULL * 8ULL)
            * static_cast<double>(kPsPerSec)
            / static_cast<double>(st_qp0.at(1023) - st_qp0.at(512));

        // B3: 3-QP 768 B UD sender on shared NIC pacer -> 1 cx5_100g responder NIC (3 UD QPs).
        const MultiQpTxRun b3_tx =
            runMultiQpTx(cx5, {3000, 3000, 3000}, 768, 64, true, 0, false, "");
        rnic_cm_config rx_cfg{};
        rx_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        rx_cfg.qpn = 1;
        rx_cfg.source = 2;
        rx_cfg.policy_context_token = 1;
        rx_cfg.sq_depth = 16;
        rx_cfg.cq_depth = 32;
        rx_cfg.packetization = 1;
        rx_cfg.receive = 1;
        rnic_cm_device* responder = rnic_cm_create(&cx5, &rx_cfg);
        if (responder == nullptr) {
            throw std::runtime_error("B3 responder construction failed");
        }
        std::vector<EmittedPacketRecord> arrivals = b3_tx.all_packets;
        std::sort(
            arrivals.begin(),
            arrivals.end(),
            [](const EmittedPacketRecord& a, const EmittedPacketRecord& b) {
                if (a.arrived_at_ps != b.arrived_at_ps) {
                    return a.arrived_at_ps < b.arrived_at_ps;
                }
                return a.qp_slot < b.qp_slot;
            });
        for (const auto& arr : arrivals) {
            rnic_cm_packet ud{};
            ud.qpn = static_cast<std::uint32_t>(arr.qp_slot + 1);
            ud.destination = 1;
            ud.psn = arr.psn;
            ud.payload_bytes = arr.payload_bytes;
            ud.wire_bytes = arr.wire_bytes;
            ud.kind = RNIC_CM_PACKET_DATA;
            ud.service = RNIC_CM_SERVICE_UD;
            ud.last_of_message = 1;
            rnic_cm_rx_result rx_res{};
            if (rnic_cm_rx_packet(responder, &ud, arr.arrived_at_ps, &rx_res)
                != RNIC_CM_OK) {
                rnic_cm_destroy(responder);
                throw std::runtime_error("B3 responder rejected UD datagram");
            }
        }
        rnic_cm_nic_counter_set b3_rx_nic{};
        rnic_cm_nic_counters(responder, &b3_rx_nic);
        rnic_cm_destroy(responder);
        const std::uint64_t b3_arr_span_ps =
            arrivals.back().arrived_at_ps - arrivals.front().arrived_at_ps;
        const double b3_rx_delivered_pps =
            static_cast<double>(b3_rx_nic.rx_packets_delivered - 1)
            * static_cast<double>(kPsPerSec)
            / static_cast<double>(b3_arr_span_ps);

        // B4: 2-QP selective CC under shared NIC pacer over a 0.5 ms active window.
        std::uint64_t b4_qp0_rate_bps = 0;
        const std::uint64_t b4_stop_ps = 502340000ULL;
        const MultiQpTxRun b4_run = runMultiQpTx(
            cx5,
            {4096, 4096},
            4096,
            64,
            true,
            0,
            false,
            "",
            true,
            24,
            b4_stop_ps,
            &b4_qp0_rate_bps);
        std::uint64_t b4_qp0_win_pkts = 0;
        std::uint64_t b4_qp1_win_pkts = 0;
        std::uint64_t b4_win_first_ps = 0;
        std::uint64_t b4_win_last_ps = 0;
        for (const auto& pkt : b4_run.all_packets) {
            if (pkt.issued_at_ps <= b4_stop_ps) {
                if (b4_win_first_ps == 0) {
                    b4_win_first_ps = pkt.issued_at_ps;
                }
                b4_win_last_ps = pkt.issued_at_ps;
                if (pkt.qp_slot == 0) {
                    ++b4_qp0_win_pkts;
                } else {
                    ++b4_qp1_win_pkts;
                }
            }
        }
        const double b4_agg_goodput_bps =
            static_cast<double>((b4_qp0_win_pkts + b4_qp1_win_pkts - 1) * 4096ULL * 8ULL)
            * static_cast<double>(kPsPerSec)
            / static_cast<double>(b4_win_last_ps - b4_win_first_ps);
        const double b4_ratio = b4_qp0_win_pkts == 0
            ? 0.0
            : static_cast<double>(b4_qp1_win_pkts)
                / static_cast<double>(b4_qp0_win_pkts);

        // B5: RATE_UPDATED ladder {10, 25, 50, 80} Gb/s.
        const std::vector<std::uint64_t> b5_targets{
            10000000000ULL, 25000000000ULL, 50000000000ULL, 80000000000ULL};
        std::vector<double> b5_measured_wire_bps;
        std::uint64_t b5_late = 0;
        for (std::uint64_t rate_bps : b5_targets) {
            rnic_cm_config lcfg{};
            lcfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
            lcfg.qpn = 5;
            lcfg.source = 1;
            lcfg.policy_context_token = 5;
            lcfg.sq_depth = 32;
            lcfg.cq_depth = 64;
            lcfg.packetization = 1;
            lcfg.receive = 1;
            lcfg.congestion_control = 1;
            lcfg.max_inflight_wqes = 32;
            rnic_cm_device* ldev = rnic_cm_create(&cx5, &lcfg);
            rnic_cm_event_info rev{};
            rev.kind = RNIC_CM_EVENT_RATE_UPDATED;
            rev.token = rate_bps;
            rnic_cm_event(ldev, &rev, 1000);

            SharedUplinkWire lwire(
                cx5.link_bps, cx5.wire_round_trip_floor_ps / 2);
            std::uint64_t lposted = 0;
            std::uint64_t lcomp = 0;
            std::uint64_t lout = 0;
            std::uint64_t lnow = 1000;
            std::uint64_t lfirst = 0;
            std::uint64_t llast = 0;
            std::vector<rnic_cm_packet> lpkts(64);
            std::vector<rnic_cm_cqe> lcqes(64);
            while (lcomp < 64) {
                for (const auto& due : lwire.takeDue(lnow)) {
                    rnic_cm_event(ldev, &due.second.event, due.first);
                }
                bool any = false;
                while (lposted < 64 && lout < 32) {
                    rnic_cm_wqe wqe{};
                    wqe.wr_id = lposted + 1;
                    wqe.destination = 2;
                    wqe.payload_bytes = 4096;
                    wqe.sge_count = 1;
                    wqe.signaled = 1;
                    std::uint64_t wid = 0;
                    if (rnic_cm_post(ldev, &wqe, lnow, &wid) != RNIC_CM_OK) {
                        break;
                    }
                    ++lposted;
                    ++lout;
                    any = true;
                }
                if (any) {
                    rnic_cm_doorbell_batch db{};
                    rnic_cm_doorbell(ldev, lnow, &db);
                }
                std::uint64_t ch = 0;
                rnic_cm_progress(ldev, lnow, &ch);
                std::size_t cnt = 0;
                rnic_cm_tx_next(ldev, lpkts.data(), lpkts.size(), &cnt);
                for (std::size_t i = 0; i < cnt; ++i) {
                    if (lfirst == 0) {
                        lfirst = lpkts[i].issued_at_ps;
                    }
                    llast = lpkts[i].issued_at_ps;
                    lwire.accept(0, lpkts[i]);
                }
                std::size_t polled = 0;
                rnic_cm_poll(ldev, lcqes.data(), lcqes.size(), lnow, &polled);
                lcomp += polled;
                lout -= polled;
                if (lcomp >= 64) {
                    break;
                }
                std::optional<std::uint64_t> nxt = lwire.nextEventTime();
                std::uint64_t dn = 0;
                if (rnic_cm_next_event_ps(ldev, &dn) == RNIC_CM_OK
                    && (!nxt.has_value() || dn < *nxt)) {
                    nxt = dn;
                }
                lnow = std::max(lnow, *nxt);
            }
            rnic_cm_counter_set cnt{};
            rnic_cm_counters(ldev, &cnt);
            b5_late += cnt.tx_late_releases;
            rnic_cm_destroy(ldev);
            const double wire_bps =
                static_cast<double>(63ULL * (4096ULL + cx5.wire_header_bytes) * 8ULL)
                * static_cast<double>(kPsPerSec)
                / static_cast<double>(llast - lfirst);
            b5_measured_wire_bps.push_back(wire_bps);
        }

        // B6: cx7_400g 4x scaling on 5-QP 512 B and 4-QP 4096 B.
        const MultiQpTxRun b6_512 =
            runMultiQpTx(cx7, {1000, 1000, 1000, 1000, 1000}, 512, 64, true, 0, false, "");
        const MultiQpTxRun b6_4k =
            runMultiQpTx(cx7, {512, 512, 512, 512}, 4096, 64, true, 0, false, "");
        const double b6_pps =
            static_cast<double>(b6_512.total_packets - 1)
            * static_cast<double>(kPsPerSec)
            / static_cast<double>(b6_512.last_packet_ps - b6_512.first_packet_ps);
        const double b6_goodput_bps =
            static_cast<double>((b6_4k.total_packets - 1) * 4096ULL * 8ULL)
            * static_cast<double>(kPsPerSec)
            / static_cast<double>(b6_4k.last_packet_ps - b6_4k.first_packet_ps);

        // R1..R6 refusal controls.
        rnic_cm_config plain_cfg{};
        plain_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        plain_cfg.qpn = 31;
        plain_cfg.source = 1;
        plain_cfg.policy_context_token = 31;
        plain_cfg.sq_depth = 16;
        plain_cfg.cq_depth = 32;
        plain_cfg.packetization = 1;
        plain_cfg.receive = 1;
        plain_cfg.congestion_control = 0;

        rnic_cm_config cc_cfg = plain_cfg;
        cc_cfg.congestion_control = 1;

        rnic_cm_device* plain_dev = rnic_cm_create(&cx5, &plain_cfg);
        rnic_cm_device* cc_dev = rnic_cm_create(&cx5, &cc_cfg);
        rnic_cm_device* pfc_dev = rnic_cm_create(&pfc_prof, &plain_cfg);

        // R1
        rnic_cm_event_info r1_ev{};
        r1_ev.kind = RNIC_CM_EVENT_RATE_UPDATED;
        r1_ev.token = 20000000000ULL;
        const int r1_rc = rnic_cm_event(plain_dev, &r1_ev, 1000);
        rnic_cm_nic_counter_set r1_nic{};
        rnic_cm_nic_counters(plain_dev, &r1_nic);
        const bool r1_ok =
            (r1_rc == RNIC_CM_ERROR_UNSUPPORTED
             && r1_nic.rp_current_rate_bps == 0);

        // R2
        rnic_cm_nic_counter_set r2_before{};
        rnic_cm_nic_counters(cc_dev, &r2_before);
        rnic_cm_event_info r2_zero{RNIC_CM_EVENT_RATE_UPDATED, 0, 0, 0, 0};
        rnic_cm_event_info r2_low{
            RNIC_CM_EVENT_RATE_UPDATED, 0, 0, 0, cx5.dcqcn_rate_floor_bps - 1};
        rnic_cm_event_info r2_high{
            RNIC_CM_EVENT_RATE_UPDATED,
            0,
            0,
            0,
            simllm::rnic::effectiveWireBps(simllm::rnic::kConnectX5_100G) + 1};
        const int r2_rc0 = rnic_cm_event(cc_dev, &r2_zero, 1000);
        const int r2_rc1 = rnic_cm_event(cc_dev, &r2_low, 1000);
        const int r2_rc2 = rnic_cm_event(cc_dev, &r2_high, 1000);
        rnic_cm_nic_counter_set r2_after{};
        rnic_cm_nic_counters(cc_dev, &r2_after);
        const bool r2_ok =
            (r2_rc0 == RNIC_CM_ERROR_ARGUMENT
             && r2_rc1 == RNIC_CM_ERROR_ARGUMENT
             && r2_rc2 == RNIC_CM_ERROR_ARGUMENT
             && r2_after.rp_current_rate_bps == r2_before.rp_current_rate_bps);

        // R3
        rnic_cm_event_info r3_pause{RNIC_CM_EVENT_PFC_PAUSED, 0, 0, 0, 1000};
        rnic_cm_event_info r3_res{RNIC_CM_EVENT_PFC_RESUMED, 0, 0, 0, 0};
        rnic_cm_packet r3_pkt{};
        r3_pkt.qpn = 31;
        r3_pkt.kind = RNIC_CM_PACKET_PFC;
        r3_pkt.payload_bytes = 1000;
        const int r3_rc0 = rnic_cm_event(cc_dev, &r3_pause, 1000);
        const int r3_rc1 = rnic_cm_event(cc_dev, &r3_res, 1000);
        const int r3_rc2 = rnic_cm_rx_packet(cc_dev, &r3_pkt, 1000, nullptr);
        rnic_cm_nic_counter_set r3_nic{};
        rnic_cm_nic_counters(cc_dev, &r3_nic);
        const bool r3_ok =
            (r3_rc0 == RNIC_CM_ERROR_UNSUPPORTED
             && r3_rc1 == RNIC_CM_ERROR_UNSUPPORTED
             && r3_rc2 == RNIC_CM_ERROR_UNSUPPORTED
             && r3_nic.rx_pause_ctrl_phy == 0);

        // R4
        rnic_cm_event_info r4_ev{RNIC_CM_EVENT_ECN_MARKED, 0, 0, 1, 0};
        const int r4_rc0 = rnic_cm_event(plain_dev, &r4_ev, 2000);
        const int r4_rc1 = rnic_cm_event(cc_dev, &r4_ev, 2000);
        rnic_cm_nic_counter_set r4_nic{};
        rnic_cm_nic_counters(cc_dev, &r4_nic);
        const bool r4_ok =
            (r4_rc0 == RNIC_CM_ERROR_UNSUPPORTED
             && r4_rc1 == RNIC_CM_ERROR_UNSUPPORTED
             && r4_nic.np_ecn_marked_roce_packets == 0);

        // R5
        rnic_cm_event_info r5_bad_res{RNIC_CM_EVENT_PFC_RESUMED, 0, 0, 0, 500};
        const int r5_rc0 = rnic_cm_event(pfc_dev, &r5_bad_res, 1000);
        rnic_cm_packet r5_cnp{};
        r5_cnp.qpn = 31;
        r5_cnp.kind = RNIC_CM_PACKET_CNP;
        const int r5_rc1 = rnic_cm_rx_packet(plain_dev, &r5_cnp, 3000, nullptr);
        const bool r5_ok =
            (r5_rc0 == RNIC_CM_ERROR_ARGUMENT
             && r5_rc1 == RNIC_CM_ERROR_UNSUPPORTED);

        rnic_cm_destroy(pfc_dev);
        rnic_cm_destroy(cc_dev);
        rnic_cm_destroy(plain_dev);

        // R6
        rnic_cm_nic_pacer* r6_pacer = rnic_cm_nic_pacer_create(&cx5);
        rnic_cm_config r6_v1 = plain_cfg;
        r6_v1.receive = 0;
        r6_v1.packetization = 0;
        rnic_cm_config r6_share = plain_cfg;
        r6_share.receive = 0;
        r6_share.queue_pairs_per_port = 2;
        rnic_cm_config r6_ok_cfg = plain_cfg;
        r6_ok_cfg.receive = 0;
        const bool r6_ok =
            (rnic_cm_create_on_nic(&cx5, &r6_ok_cfg, nullptr) == nullptr)
            && (rnic_cm_create_on_nic(&cx5, &r6_v1, r6_pacer) == nullptr)
            && (rnic_cm_create_on_nic(&cx5, &r6_share, r6_pacer) == nullptr)
            && (rnic_cm_create_on_nic(&cx7, &r6_ok_cfg, r6_pacer) == nullptr);
        rnic_cm_nic_pacer_destroy(r6_pacer);

        std::uint64_t total_late = g5_unshared.late_releases
            + g5_shared.late_releases + e2_a.late_releases + e2_b.late_releases
            + e3_res_a.late_releases + e3_res_b.late_releases
            + e3_exp.late_releases + e4_ev_cnp.late_releases
            + e4_rx_cnp_a.late_releases + e4_rx_cnp_b.late_releases
            + e4_rx_pfc_a.late_releases + e4_rx_pfc_b.late_releases
            + e5_rev.late_releases + e5_rep.late_releases
            + b2_equal.late_releases + b2_borrow_shared.late_releases
            + b2_borrow_static.late_releases + b3_tx.late_releases
            + b4_run.late_releases + b5_late + b6_512.late_releases
            + b6_4k.late_releases;
        std::uint64_t total_errors = g5_unshared.total_errors
            + g5_shared.total_errors + e2_a.errors + e3_res_a.errors
            + e3_exp.errors + e4_rx_cnp_a.errors + e4_rx_pfc_a.errors
            + b2_equal.total_errors + b2_borrow_shared.total_errors
            + b3_tx.total_errors + b4_run.total_errors + b6_512.total_errors
            + b6_4k.total_errors;
        bool byte_conservation_ok = true;
        for (const auto& r : b1_runs) {
            total_late += r.late_releases;
            total_errors += r.total_errors;
            if (r.total_completions != r.total_posted
                || r.total_payload_bytes != r.total_posted * 512ULL
                || r.total_wire_bytes
                    != r.total_packets * (512ULL + cx5.wire_header_bytes)) {
                byte_conservation_ok = false;
            }
        }
        if (b2_equal.total_completions != b2_equal.total_posted
            || b3_tx.total_completions != b3_tx.total_posted
            || b4_run.total_completions != b4_run.total_posted
            || b6_512.total_completions != b6_512.total_posted
            || b6_4k.total_completions != b6_4k.total_posted) {
            byte_conservation_ok = false;
        }

        const MultiQpTxRun& e5_fwd = b1_runs.at(3);
        const bool g4_traces_ok =
            (e2_a.trace == e2_b.trace && !e2_a.trace.empty())
            && (e3_res_a.trace == e3_res_b.trace && !e3_res_a.trace.empty())
            && (e4_rx_cnp_a.trace == e4_rx_cnp_b.trace
                && !e4_rx_cnp_a.trace.empty())
            && (e4_rx_pfc_a.trace == e4_rx_pfc_b.trace
                && !e4_rx_pfc_a.trace.empty())
            && (e5_fwd.traces == e5_rep.traces && e5_fwd.traces.size() == 5)
            && (e5_fwd.traces == e5_rev.traces)
            && (e5_fwd.per_qp_packet_ps == e5_rev.per_qp_packet_ps);

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "{\n";
        std::cout << "  \"abi\": {\n"
                  << "    \"event_info_bytes\": " << sizeof(rnic_cm_event_info) << ",\n"
                  << "    \"profile_bytes\": " << sizeof(rnic_cm_profile) << ",\n"
                  << "    \"config_bytes\": " << sizeof(rnic_cm_config) << ",\n"
                  << "    \"packet_bytes\": " << sizeof(rnic_cm_packet) << ",\n"
                  << "    \"rx_result_bytes\": " << sizeof(rnic_cm_rx_result) << ",\n"
                  << "    \"cqe_bytes\": " << sizeof(rnic_cm_cqe) << ",\n"
                  << "    \"counter_set_bytes\": " << sizeof(rnic_cm_counter_set) << ",\n"
                  << "    \"nic_counter_set_bytes\": " << sizeof(rnic_cm_nic_counter_set) << ",\n"
                  << "    \"single_qp_shared_vs_unshared_identical\": "
                  << (g5_single_qp_identical ? "true" : "false") << "\n"
                  << "  },\n";
        std::cout << "  \"guards\": {\n"
                  << "    \"total_late_releases\": " << total_late << ",\n"
                  << "    \"total_errors\": " << total_errors << ",\n"
                  << "    \"byte_conservation_ok\": " << (byte_conservation_ok ? "true" : "false") << ",\n"
                  << "    \"trace_and_order_determinism_ok\": " << (g4_traces_ok ? "true" : "false") << "\n"
                  << "  },\n";
        std::cout << "  \"e1_profile\": {\n"
                  << "    \"cx5_rx_pps_per_nic_value\": " << cx5.rx_pps_per_nic << ",\n"
                  << "    \"cx5_rx_pps_per_nic_declared_in_json\": "
                  << (cx5_json.find("\"rx_pps_per_nic\":{\"v\":9650000,\"e\":\"declared\"}") != std::string::npos ? "true" : "false") << ",\n"
                  << "    \"cx5_ud_calibrated_opaque_in_json\": "
                  << (cx5_json.find("\"rx_pps_per_qp_ud\":{\"v\":5510000,\"e\":\"calibrated-opaque\"}") != std::string::npos ? "true" : "false") << ",\n"
                  << "    \"cx7_rx_pps_per_nic_value\": " << cx7.rx_pps_per_nic << ",\n"
                  << "    \"cx7_rx_pps_per_nic_declared_in_json\": "
                  << (cx7_json.find("\"rx_pps_per_nic\":{\"v\":38600000,\"e\":\"declared\"}") != std::string::npos ? "true" : "false") << ",\n"
                  << "    \"sha256_facade_matches_native\": " << (e1_sha_ok ? "true" : "false") << ",\n"
                  << "    \"cx5_sha256\": \"" << cx5_sha_native << "\",\n"
                  << "    \"cx7_sha256\": \"" << cx7_sha_native << "\"\n"
                  << "  },\n";
        std::cout << "  \"e2_rate_updated\": {\n"
                  << "    \"rp_current_rate_bps\": " << e2_a.nic.rp_current_rate_bps << ",\n"
                  << "    \"rp_min_rate_bps\": " << e2_a.nic.rp_min_rate_bps << ",\n"
                  << "    \"rp_cnp_handled\": " << e2_a.nic.rp_cnp_handled << ",\n"
                  << "    \"rp_cnp_ignored\": " << e2_a.nic.rp_cnp_ignored << ",\n"
                  << "    \"packet_timestamps_ps\": ";
        printU64Array(e2_a.packet_ps);
        std::cout << "\n  },\n";
        std::cout << "  \"e3_pfc\": {\n"
                  << "    \"resumed_packet_timestamps_ps\": ";
        printU64Array(e3_res_a.packet_ps);
        std::cout << ",\n    \"expired_packet_timestamps_ps\": ";
        printU64Array(e3_exp.packet_ps);
        std::cout << ",\n    \"rx_pause_ctrl_phy\": " << e3_res_a.nic.rx_pause_ctrl_phy << "\n"
                  << "  },\n";
        const bool e4_cnp_match =
            (e4_ev_cnp.packet_ps == e4_rx_cnp_a.packet_ps)
            && (e4_ev_cnp.nic.rp_current_rate_bps
                == e4_rx_cnp_a.nic.rp_current_rate_bps)
            && (e4_ev_cnp.nic.rp_alpha_ppm == e4_rx_cnp_a.nic.rp_alpha_ppm)
            && (e4_rx_cnp_a.nic.rp_cnp_handled == 1);
        const bool e4_pfc_match = (e3_res_a.packet_ps == e4_rx_pfc_a.packet_ps);
        std::cout << "  \"e4_rx_control_parity\": {\n"
                  << "    \"cnp_packet_matches_event\": " << (e4_cnp_match ? "true" : "false") << ",\n"
                  << "    \"pfc_packet_matches_event\": " << (e4_pfc_match ? "true" : "false") << ",\n"
                  << "    \"cnp_cut_rate_bps\": " << e4_rx_cnp_a.nic.rp_current_rate_bps << "\n"
                  << "  },\n";
        std::cout << "  \"e5_closed_form\": {\n"
                  << "    \"first_packet_ps\": " << e5_fwd.first_packet_ps << ",\n"
                  << "    \"last_packet_ps\": " << e5_fwd.last_packet_ps << ",\n"
                  << "    \"total_packets\": " << e5_fwd.total_packets << ",\n"
                  << "    \"strict_round_robin\": " << (e5_fwd.strict_round_robin ? "true" : "false") << ",\n"
                  << "    \"per_qp_packets\": ";
        printU64Array(e5_fwd.per_qp_packets);
        std::cout << "\n  },\n";
        std::cout << "  \"b1_512b_sweep\": [\n";
        for (std::size_t i = 0; i < b1_runs.size(); ++i) {
            const auto& r = b1_runs[i];
            const double agg_pps =
                static_cast<double>(r.total_packets - 1)
                * static_cast<double>(kPsPerSec)
                / static_cast<double>(r.last_packet_ps - r.first_packet_ps);
            std::cout << "    {\"qps\": " << r.qps
                      << ", \"aggregate_pps\": " << agg_pps
                      << ", \"per_qp_pps\": [";
            for (std::size_t q = 0; q < r.qps; ++q) {
                if (q > 0) {
                    std::cout << ", ";
                }
                const double qpps =
                    static_cast<double>(r.per_qp_packets[q] - 1)
                    * static_cast<double>(kPsPerSec)
                    / static_cast<double>(r.per_qp_last_ps[q] - r.per_qp_first_ps[q]);
                std::cout << qpps;
            }
            std::cout << "]}" << (i + 1 < b1_runs.size() ? "," : "") << "\n";
        }
        std::cout << "  ],\n";
        std::cout << "  \"b2_4kib_fair_and_borrow\": {\n"
                  << "    \"equal_load_aggregate_goodput_bps\": " << b2_eq_agg_bps << ",\n"
                  << "    \"equal_load_per_qp_goodput_bps\": ["
                  << b2_eq_per_qp_bps[0] << ", " << b2_eq_per_qp_bps[1] << ", "
                  << b2_eq_per_qp_bps[2] << ", " << b2_eq_per_qp_bps[3] << "],\n"
                  << "    \"shared_pacer_solo_tail_goodput_bps\": " << b2_shared_tail_bps << ",\n"
                  << "    \"static_standin_solo_tail_goodput_bps\": " << b2_static_tail_bps << "\n"
                  << "  },\n";
        std::cout << "  \"b3_ud_rx_nic_cap\": {\n"
                  << "    \"rx_packets_offered\": " << b3_rx_nic.rx_packets_offered << ",\n"
                  << "    \"rx_packets_delivered\": " << b3_rx_nic.rx_packets_delivered << ",\n"
                  << "    \"rx_discards_rate\": " << b3_rx_nic.rx_discards_rate << ",\n"
                  << "    \"rx_discards_meter\": " << b3_rx_nic.rx_discards_meter << ",\n"
                  << "    \"rx_out_of_sequence\": " << b3_rx_nic.out_of_sequence << ",\n"
                  << "    \"rx_delivered_pps\": " << b3_rx_delivered_pps << "\n"
                  << "  },\n";
        std::cout << "  \"b4_selective_cc\": {\n"
                  << "    \"congested_qp0_rate_bps\": " << b4_qp0_rate_bps << ",\n"
                  << "    \"qp0_window_packets\": " << b4_qp0_win_pkts << ",\n"
                  << "    \"qp1_window_packets\": " << b4_qp1_win_pkts << ",\n"
                  << "    \"aggregate_goodput_bps\": " << b4_agg_goodput_bps << ",\n"
                  << "    \"uncongested_over_congested_ratio\": " << b4_ratio << "\n"
                  << "  },\n";
        std::cout << "  \"b5_rate_updated_ladder\": {\n"
                  << "    \"measured_wire_bps\": ["
                  << b5_measured_wire_bps[0] << ", " << b5_measured_wire_bps[1] << ", "
                  << b5_measured_wire_bps[2] << ", " << b5_measured_wire_bps[3] << "]\n"
                  << "  },\n";
        const double cx5_5qp_pps =
            static_cast<double>(e5_fwd.total_packets - 1)
            * static_cast<double>(kPsPerSec)
            / static_cast<double>(e5_fwd.last_packet_ps - e5_fwd.first_packet_ps);
        std::cout << "  \"b6_cx7_scaling\": {\n"
                  << "    \"cx7_5qp_512b_pps\": " << b6_pps << ",\n"
                  << "    \"cx7_4qp_4kib_goodput_bps\": " << b6_goodput_bps << ",\n"
                  << "    \"pps_ratio_over_cx5\": " << (b6_pps / cx5_5qp_pps) << ",\n"
                  << "    \"goodput_ratio_over_cx5\": " << (b6_goodput_bps / b2_eq_agg_bps) << "\n"
                  << "  },\n";
        std::cout << "  \"refusals\": {\n"
                  << "    \"R1\": " << (r1_ok ? "true" : "false") << ",\n"
                  << "    \"R2\": " << (r2_ok ? "true" : "false") << ",\n"
                  << "    \"R3\": " << (r3_ok ? "true" : "false") << ",\n"
                  << "    \"R4\": " << (r4_ok ? "true" : "false") << ",\n"
                  << "    \"R5\": " << (r5_ok ? "true" : "false") << ",\n"
                  << "    \"R6\": " << (r6_ok ? "true" : "false") << "\n"
                  << "  }\n";
        std::cout << "}\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "simllm_rnic_nic_pacer_control_probe: " << err.what() << '\n';
        return 1;
    }
}
