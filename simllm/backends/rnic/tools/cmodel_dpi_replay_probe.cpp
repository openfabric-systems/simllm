#include "simllm/rnic/rnic_cmodel_dpi.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

std::string readBytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    require(in.is_open(), "unable to read " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void writeBytes(const fs::path& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(out.is_open(), "unable to write " + path.string());
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
    require(out.good(), "failed flushing " + path.string());
}

std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream ss(text);
    std::string line;
    while (std::getline(ss, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!line.empty()) {
            out.push_back(line);
        }
    }
    return out;
}

std::string joinLines(const std::vector<std::string>& lines) {
    std::string out;
    for (const std::string& l : lines) {
        out += l;
        out.push_back('\n');
    }
    return out;
}

struct SnapshotPair {
    rnic_dpi_counter_set dev{};
    rnic_dpi_nic_counter_set nic{};
};

bool sameCounters(const SnapshotPair& a, const SnapshotPair& b) {
    return std::memcmp(&a.dev, &b.dev, sizeof(rnic_dpi_counter_set)) == 0
        && std::memcmp(&a.nic, &b.nic, sizeof(rnic_dpi_nic_counter_set)) == 0;
}

void recordAbi1FlowExtent(const fs::path& trace_path) {
    rnic_cm_profile prof{};
    require(
        rnic_cm_profile_preset("cx5_100g", &prof) == RNIC_CM_OK,
        "cx5_100g preset");
    rnic_cm_config cfg{};
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 7;
    cfg.source = 0;
    cfg.policy_context_token = 1;
    cfg.sq_depth = 4;
    cfg.cq_depth = 8;
    cfg.packetization = 0;
    cfg.trace_enabled = 1;

    rnic_cm_device* dev = rnic_cm_create(&prof, &cfg);
    require(dev != nullptr, "ABI v1 device create");

    constexpr std::uint64_t kMessages = 6;
    constexpr std::uint64_t kPayloadBytes = 8192;
    constexpr std::uint64_t kWireLatencyPs = 1050000;

    std::map<std::uint64_t, std::vector<std::uint64_t>> wire;
    std::uint64_t next_wr = 1;
    std::uint64_t completed = 0;
    std::uint64_t now_ps = 0;
    std::vector<rnic_cm_packet> pkts(16);
    std::vector<rnic_cm_cqe> cqes(16);

    auto drain_tx = [&]() {
        std::size_t count = 0;
        do {
            require(
                rnic_cm_tx_next(dev, pkts.data(), pkts.size(), &count)
                    == RNIC_CM_OK,
                "abi1 tx_next");
            for (std::size_t i = 0; i < count; ++i) {
                wire[pkts[i].issued_at_ps + kWireLatencyPs].push_back(
                    pkts[i].token);
            }
        } while (count == pkts.size());
    };

    while (completed < kMessages) {
        bool posted = false;
        while (next_wr <= kMessages) {
            rnic_cm_wqe wqe{};
            wqe.wr_id = next_wr;
            wqe.destination = 3;
            wqe.payload_bytes = kPayloadBytes;
            wqe.sge_count = 1;
            wqe.signaled = 1;
            std::uint64_t wqe_id = 0;
            const int rc = rnic_cm_post(dev, &wqe, now_ps, &wqe_id);
            if (rc == RNIC_CM_ERROR_SQ_FULL) {
                break;
            }
            require(rc == RNIC_CM_OK, "abi1 post");
            ++next_wr;
            posted = true;
        }
        if (posted) {
            rnic_cm_doorbell_batch batch{};
            require(
                rnic_cm_doorbell(dev, now_ps, &batch) == RNIC_CM_OK,
                "abi1 doorbell");
        }
        drain_tx();
        std::uint64_t changes = 0;
        require(
            rnic_cm_progress(dev, now_ps, &changes) == RNIC_CM_OK,
            "abi1 progress");
        drain_tx();

        std::size_t polled = 0;
        require(
            rnic_cm_poll(dev, cqes.data(), cqes.size(), now_ps, &polled)
                == RNIC_CM_OK,
            "abi1 poll");
        completed += polled;
        if (completed >= kMessages) {
            break;
        }

        std::uint64_t dev_next = 0;
        std::optional<std::uint64_t> next_ps;
        if (rnic_cm_next_event_ps(dev, &dev_next) == RNIC_CM_OK) {
            next_ps = dev_next;
        }
        if (!wire.empty()) {
            const std::uint64_t wt = wire.begin()->first;
            next_ps = next_ps.has_value() ? std::min(*next_ps, wt) : wt;
        }
        require(next_ps.has_value(), "abi1 next_ps");
        now_ps = std::max(now_ps, *next_ps);
        while (!wire.empty() && wire.begin()->first <= now_ps) {
            const std::uint64_t due = wire.begin()->first;
            for (const std::uint64_t tok : wire.begin()->second) {
                rnic_cm_event_info ev{};
                ev.kind = RNIC_CM_EVENT_EXTENT_DELIVERED;
                ev.token = tok;
                require(rnic_cm_event(dev, &ev, due) == RNIC_CM_OK, "abi1 ev");
            }
            wire.erase(wire.begin());
        }
    }

    require(
        rnic_cm_trace(dev, trace_path.string().c_str()) == RNIC_CM_OK,
        "abi1 trace");
    rnic_cm_destroy(dev);
}

void recordPacketizedTx(
    const std::string& preset,
    std::uint64_t messages,
    const fs::path& trace_path,
    bool use_dpi_writer = false) {
    rnic_cm_profile prof{};
    require(
        rnic_cm_profile_preset(preset.c_str(), &prof) == RNIC_CM_OK,
        "preset " + preset);

    rnic_dpi_config cfg{};
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 7;
    cfg.source = 0;
    cfg.policy_context_token = 1;
    cfg.sq_depth = 16;
    cfg.cq_depth = 32;
    cfg.packetization = 1;
    cfg.trace_enabled = 1;

    void* dev = rnic_dpi_create_preset(preset.c_str(), &cfg);
    require(dev != nullptr, "packetized create");

    const std::uint64_t one_way_ps = prof.wire_round_trip_floor_ps / 2;
    std::map<std::pair<std::uint64_t, std::uint64_t>, rnic_dpi_event_info> wire;
    std::uint64_t wire_seq = 1;
    std::uint64_t link_free_ps = 0;
    std::uint64_t rem = 0;

    auto schedule_wire = [&](const rnic_dpi_packet& pkt) {
        const std::uint64_t start = std::max(pkt.issued_at_ps, link_free_ps);
        const std::uint64_t num = pkt.wire_bytes * 8ULL * 1000000000000ULL + rem;
        rem = num % prof.link_bps;
        const std::uint64_t ser = num / prof.link_bps;
        const std::uint64_t fin = start + ser;
        link_free_ps = fin;
        rnic_dpi_event_info e1{};
        e1.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
        e1.token = pkt.token;
        wire.emplace(std::make_pair(fin, wire_seq++), e1);
        rnic_dpi_event_info e2{};
        e2.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
        e2.token = pkt.token;
        wire.emplace(std::make_pair(fin + one_way_ps, wire_seq++), e2);
        rnic_dpi_event_info e3{};
        e3.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
        e3.token = pkt.token;
        wire.emplace(std::make_pair(fin + 2 * one_way_ps, wire_seq++), e3);
    };

    std::uint64_t next_wr = 1;
    std::uint64_t completed = 0;
    std::uint64_t outstanding = 0;
    std::uint64_t now_ps = 0;

    while (completed < messages) {
        while (!wire.empty() && wire.begin()->first.first <= now_ps) {
            const std::uint64_t due = wire.begin()->first.first;
            const rnic_dpi_event_info ev = wire.begin()->second;
            wire.erase(wire.begin());
            require(rnic_dpi_event(dev, &ev, due) == RNIC_CM_OK, "wire event");
        }
        bool posted = false;
        while (next_wr <= messages && outstanding < 16) {
            rnic_dpi_wqe wqe{};
            wqe.wr_id = next_wr;
            wqe.destination = 1;
            wqe.payload_bytes = 8192;
            wqe.sge_count = 1;
            wqe.signaled = 1;
            std::uint64_t wqe_id = 0;
            const int32_t rc = rnic_dpi_post(dev, &wqe, now_ps, &wqe_id);
            if (rc == RNIC_CM_ERROR_SQ_FULL) {
                break;
            }
            require(rc == RNIC_CM_OK, "tx post");
            ++next_wr;
            ++outstanding;
            posted = true;
        }
        if (posted) {
            rnic_dpi_doorbell_batch batch{};
            require(
                rnic_dpi_doorbell(dev, now_ps, &batch) == RNIC_CM_OK,
                "tx doorbell");
        }
        std::uint64_t changes = 0;
        require(
            rnic_dpi_progress(dev, now_ps, &changes) == RNIC_CM_OK,
            "tx progress");
        for (;;) {
            uint32_t has_pkt = 0;
            rnic_dpi_packet pkt{};
            require(
                rnic_dpi_tx_pop_one(dev, &has_pkt, &pkt) == RNIC_CM_OK,
                "tx pop");
            if (!has_pkt) {
                break;
            }
            schedule_wire(pkt);
        }
        std::vector<rnic_cm_cqe> cqes(32);
        std::size_t polled = 0;
        require(
            rnic_cm_poll(
                static_cast<rnic_cm_device*>(dev),
                cqes.data(),
                cqes.size(),
                now_ps,
                &polled)
                == RNIC_CM_OK,
            "tx batch poll");
        completed += polled;
        outstanding -= polled;
        if (completed >= messages) {
            break;
        }
        std::uint64_t dev_next = 0;
        std::optional<std::uint64_t> next_ps;
        if (rnic_dpi_next_event_ps(dev, &dev_next) == RNIC_CM_OK) {
            next_ps = dev_next;
        }
        if (!wire.empty()) {
            const std::uint64_t wt = wire.begin()->first.first;
            next_ps = next_ps.has_value() ? std::min(*next_ps, wt) : wt;
        }
        require(next_ps.has_value(), "tx next_ps");
        now_ps = std::max(now_ps, *next_ps);
    }

    if (use_dpi_writer) {
        require(
            rnic_dpi_write_trace(dev, trace_path.string().c_str())
                == RNIC_CM_OK,
            "dpi trace write");
    } else {
        require(
            rnic_cm_trace(
                static_cast<rnic_cm_device*>(dev), trace_path.string().c_str())
                == RNIC_CM_OK,
            "cm trace write");
    }
    rnic_dpi_destroy(dev);
}

void recordOpenLoopArrivalTrace(
    std::uint64_t messages,
    const fs::path& trace_path) {
    rnic_dpi_config cfg{};
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 7;
    cfg.policy_context_token = 1;
    cfg.sq_depth = 16;
    cfg.cq_depth = 32;
    cfg.packetization = 1;
    cfg.trace_enabled = 1;

    void* dev = rnic_dpi_create_preset("cx5_100g", &cfg);
    require(dev != nullptr, "open-loop create");

    constexpr std::uint64_t kArrivalStepPs = 500000ULL;
    constexpr std::uint64_t kWireOneWayPs = 400000ULL;
    std::map<std::pair<std::uint64_t, std::uint64_t>, rnic_dpi_event_info>
        events;
    std::uint64_t seq = 1;
    std::uint64_t next_arrival_idx = 0;
    std::uint64_t now_ps = 0;
    std::vector<rnic_cm_cqe> cqes(32);

    while (next_arrival_idx < messages) {
        const std::uint64_t arrival_target_ps =
            next_arrival_idx * kArrivalStepPs;
        while (true) {
            std::uint64_t dev_next = 0;
            std::optional<std::uint64_t> next_ps;
            if (rnic_dpi_next_event_ps(dev, &dev_next) == RNIC_CM_OK
                && dev_next <= arrival_target_ps) {
                next_ps = dev_next;
            }
            if (!events.empty()
                && events.begin()->first.first <= arrival_target_ps) {
                const std::uint64_t et = events.begin()->first.first;
                next_ps = next_ps.has_value() ? std::min(*next_ps, et) : et;
            }
            if (!next_ps.has_value()) {
                break;
            }
            now_ps = std::max(now_ps, *next_ps);
            while (!events.empty() && events.begin()->first.first <= now_ps) {
                const std::uint64_t due = events.begin()->first.first;
                const rnic_dpi_event_info ev = events.begin()->second;
                events.erase(events.begin());
                require(
                    rnic_dpi_event(dev, &ev, due) == RNIC_CM_OK,
                    "open-loop event");
            }
            std::uint64_t ch = 0;
            require(
                rnic_dpi_progress(dev, now_ps, &ch) == RNIC_CM_OK,
                "open-loop progress");
            for (;;) {
                uint32_t has_pkt = 0;
                rnic_dpi_packet pkt{};
                require(
                    rnic_dpi_tx_pop_one(dev, &has_pkt, &pkt) == RNIC_CM_OK,
                    "open-loop pop");
                if (!has_pkt) {
                    break;
                }
                for (std::uint32_t k :
                     {static_cast<std::uint32_t>(
                          RNIC_CM_EVENT_PACKET_TX_FINISHED),
                      static_cast<std::uint32_t>(
                          RNIC_CM_EVENT_PACKET_RX_ARRIVED),
                      static_cast<std::uint32_t>(
                          RNIC_CM_EVENT_PACKET_DELIVERED)}) {
                    rnic_dpi_event_info ev{};
                    ev.kind = k;
                    ev.token = pkt.token;
                    const std::uint64_t offset =
                        k == RNIC_CM_EVENT_PACKET_TX_FINISHED
                        ? 50000ULL
                        : (k == RNIC_CM_EVENT_PACKET_RX_ARRIVED
                               ? kWireOneWayPs
                               : 2 * kWireOneWayPs);
                    events.emplace(
                        std::make_pair(pkt.issued_at_ps + offset, seq++), ev);
                }
            }
            std::size_t polled = 0;
            require(
                rnic_cm_poll(
                    static_cast<rnic_cm_device*>(dev),
                    cqes.data(),
                    cqes.size(),
                    now_ps,
                    &polled)
                    == RNIC_CM_OK,
                "open-loop poll");
        }

        now_ps = std::max(now_ps, arrival_target_ps);
        rnic_dpi_wqe wqe{};
        wqe.wr_id = next_arrival_idx + 1;
        wqe.destination = 1;
        wqe.payload_bytes = 4096;
        wqe.sge_count = 1;
        wqe.signaled = 1;
        std::uint64_t wqe_id = 0;
        require(
            rnic_dpi_post(dev, &wqe, now_ps, &wqe_id) == RNIC_CM_OK,
            "open-loop post");
        rnic_dpi_doorbell_batch db{};
        require(
            rnic_dpi_doorbell(dev, now_ps, &db) == RNIC_CM_OK,
            "open-loop doorbell");
        ++next_arrival_idx;
    }

    require(
        rnic_dpi_write_trace(dev, trace_path.string().c_str()) == RNIC_CM_OK,
        "open-loop write trace");
    rnic_dpi_destroy(dev);
}

void recordSerializedRxTrace(
    const fs::path& trace_path,
    std::uint64_t* out_d1,
    std::uint64_t* out_d2) {
    rnic_dpi_config cfg{};
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 7;
    cfg.policy_context_token = 1;
    cfg.sq_depth = 16;
    cfg.cq_depth = 32;
    cfg.packetization = 1;
    cfg.receive = 1;
    cfg.trace_enabled = 1;

    rnic_dpi_rx_service_config svc{};
    svc.version = SIMLLM_RNIC_CM_RX_SERVICE_VERSION;
    svc.mode = RNIC_CM_RX_SERVICE_SERIALIZED_PACKET_BEATS;
    svc.ready_semantics = RNIC_CM_RX_READY_CONTINUOUS;
    svc.beat_bytes = 64;
    svc.period_ps = 5000;
    svc.phase_ps = 2500;
    svc.token_capacity_bytes = 4224;

    void* dev = rnic_dpi_create_preset_with_rx_service("cx5_100g", &cfg, &svc);
    require(dev != nullptr, "E3 serialized rx create");

    rnic_dpi_packet p1{};
    p1.kind = RNIC_CM_PACKET_DATA;
    p1.service = RNIC_CM_SERVICE_UD;
    p1.qpn = 7;
    p1.psn = 0;
    p1.payload_bytes = 85;
    p1.wire_bytes = 85;
    rnic_dpi_rx_result r1{};
    require(
        rnic_dpi_rx_packet(dev, &p1, 2500, &r1) == RNIC_CM_OK
            && r1.outcome == RNIC_CM_RX_DELIVERED,
        "E3 p1");
    require(
        rnic_dpi_next_event_ps(dev, out_d1) == RNIC_CM_OK
            && *out_d1 == 12500,
        "E3 first deadline");
    std::uint64_t ch = 0;
    require(
        rnic_dpi_progress(dev, *out_d1, &ch) == RNIC_CM_OK,
        "E3 progress 12500");
    require(
        rnic_dpi_next_event_ps(dev, out_d2) == RNIC_CM_OK
            && *out_d2 == 17500,
        "E3 second deadline");
    require(
        rnic_dpi_progress(dev, *out_d2, &ch) == RNIC_CM_OK,
        "E3 progress 17500");

    rnic_dpi_packet p2 = p1;
    p2.psn = 1;
    p2.payload_bytes = 64;
    p2.wire_bytes = 64;
    rnic_dpi_rx_result r2{};
    require(
        rnic_dpi_rx_packet(dev, &p2, 202500, &r2) == RNIC_CM_OK
            && r2.outcome == RNIC_CM_RX_DELIVERED,
        "E3 p2");
    std::uint64_t d3 = 0;
    require(
        rnic_dpi_next_event_ps(dev, &d3) == RNIC_CM_OK && d3 == 212500,
        "E3 p2 deadline");
    require(rnic_dpi_progress(dev, d3, &ch) == RNIC_CM_OK, "E3 drain");
    require(
        rnic_dpi_write_trace(dev, trace_path.string().c_str()) == RNIC_CM_OK,
        "E3 trace write");
    rnic_dpi_destroy(dev);
}

void recordFullDuplexCcPfcTrace(
    const fs::path& trace_path,
    rnic_dpi_profile_params* out_caller_prof,
    rnic_dpi_replay_options* out_opts,
    std::vector<SnapshotPair>* out_live_snapshots) {
    rnic_dpi_profile_params prof{};
    require(
        rnic_dpi_profile_preset("cx5_100g", &prof) == RNIC_CM_OK,
        "E4 preset");
    prof.pfc_enabled = 1;
    prof.derived_link_factor = 1;
    *out_caller_prof = prof;

    rnic_dpi_config cfg{};
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 11;
    cfg.source = 1;
    cfg.policy_context_token = 11;
    cfg.sq_depth = 16;
    cfg.cq_depth = 32;
    cfg.packetization = 1;
    cfg.receive = 1;
    cfg.congestion_control = 1;
    cfg.max_inflight_wqes = 16;
    cfg.trace_enabled = 1;

    std::memset(out_opts, 0, sizeof(*out_opts));
    out_opts->version = SIMLLM_RNIC_DPI_ABI_VERSION;
    out_opts->use_caller_profile = 1;
    out_opts->has_config_overrides = 1;
    out_opts->receive = 1;
    out_opts->congestion_control = 1;
    out_opts->source = 1;
    out_opts->policy_context_token = 11;
    out_opts->max_inflight_wqes = 16;
    out_opts->default_rx_last_of_message = 0;

    void* dev = rnic_dpi_create("cx5_100g_pfc", "cx5_100g", &prof, &cfg);
    require(dev != nullptr, "E4 create");

    out_live_snapshots->clear();
    auto snap = [&](std::size_t repeat = 1) {
        SnapshotPair sp{};
        require(rnic_dpi_counters(dev, &sp.dev) == RNIC_CM_OK, "E4 dev snap");
        require(
            rnic_dpi_nic_counters(dev, &sp.nic) == RNIC_CM_OK, "E4 nic snap");
        for (std::size_t r = 0; r < repeat; ++r) {
            out_live_snapshots->push_back(sp);
        }
    };
    snap(); /* Line 1: create */

    std::uint64_t now_ps = 1000;
    /* Rate update to 20 Gb/s at t = 1,000 ps. */
    rnic_dpi_event_info rate_ev{};
    rate_ev.kind = RNIC_CM_EVENT_RATE_UPDATED;
    rate_ev.token = 20000000000ULL;
    require(rnic_dpi_event(dev, &rate_ev, now_ps) == RNIC_CM_OK, "E4 rate");
    snap();

    /* Post + doorbell 16,384 B WQE (4 packets, PSNs 0..3) at t = 1,000 ps. */
    rnic_dpi_wqe wqe{};
    wqe.wr_id = 101;
    wqe.destination = 2;
    wqe.payload_bytes = 16384;
    wqe.sge_count = 1;
    wqe.signaled = 1;
    std::uint64_t wqe_id = 0;
    require(rnic_dpi_post(dev, &wqe, now_ps, &wqe_id) == RNIC_CM_OK, "E4 post");
    snap();
    rnic_dpi_doorbell_batch db{};
    require(rnic_dpi_doorbell(dev, now_ps, &db) == RNIC_CM_OK, "E4 doorbell");
    snap();

    std::vector<rnic_dpi_packet> issued;
    auto step_and_pop = [&](std::uint64_t t) {
        now_ps = std::max(now_ps, t);
        std::uint64_t ch = 0;
        require(
            rnic_dpi_progress(dev, now_ps, &ch) == RNIC_CM_OK, "E4 progress");
        snap();
        for (;;) {
            uint32_t has_pkt = 0;
            rnic_dpi_packet pkt{};
            require(
                rnic_dpi_tx_pop_one(dev, &has_pkt, &pkt) == RNIC_CM_OK,
                "E4 pop");
            if (!has_pkt) {
                break;
            }
            issued.push_back(pkt);
            snap();
        }
    };

    auto advance_to = [&](std::uint64_t target_ps) {
        std::uint64_t next_ev = 0;
        while (rnic_dpi_next_event_ps(dev, &next_ev) == RNIC_CM_OK
               && next_ev <= target_ps) {
            step_and_pop(next_ev);
        }
        now_ps = std::max(now_ps, target_ps);
    };

    /* Advance through first two packets (2,341,000 and 4,005,000 ps) to 4,100,000 ps. */
    advance_to(4100000);
    require(issued.size() == 2, "E4 first two packets issued");

    /* PFC pause at 4,100,000 ps and early resume at 5,000,000 ps. */
    rnic_dpi_event_info pause_ev{};
    pause_ev.kind = RNIC_CM_EVENT_PFC_PAUSED;
    pause_ev.token = 5000000ULL;
    require(rnic_dpi_event(dev, &pause_ev, now_ps) == RNIC_CM_OK, "E4 pause");
    snap();
    advance_to(5000000);
    rnic_dpi_event_info res_ev{};
    res_ev.kind = RNIC_CM_EVENT_PFC_RESUMED;
    require(rnic_dpi_event(dev, &res_ev, now_ps) == RNIC_CM_OK, "E4 resume");
    snap();

    /* Advance to 8,000,000 ps so packets 2 and 3 emit cleanly. */
    advance_to(8000000);
    require(issued.size() == 4, "E4 all four initial packets issued");

    /* Deliver wire events at t = 8,000,000 ps: PSN 0 completes, while PSNs 1..3
     * finish TX without delivery so they remain live for go-back-N NAK recovery. */
    for (std::size_t idx = 0; idx < issued.size(); ++idx) {
        rnic_dpi_event_info tx_fin{};
        tx_fin.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
        tx_fin.token = issued[idx].token;
        require(
            rnic_dpi_event(dev, &tx_fin, now_ps) == RNIC_CM_OK,
            "E4 wire tx_fin");
        snap();
        if (idx == 0) {
            for (std::uint32_t k :
                 {static_cast<std::uint32_t>(RNIC_CM_EVENT_PACKET_RX_ARRIVED),
                  static_cast<std::uint32_t>(RNIC_CM_EVENT_PACKET_DELIVERED)}) {
                rnic_dpi_event_info ev{};
                ev.kind = k;
                ev.token = issued[idx].token;
                require(
                    rnic_dpi_event(dev, &ev, now_ps) == RNIC_CM_OK,
                    "E4 wire psn0");
                snap();
            }
        }
    }

    /* Inbound RC packet PSN 0 (in-order) + PSN 2 (out-of-sequence -> NAK). */
    advance_to(8200000);
    rnic_dpi_packet rx0{};
    rx0.kind = RNIC_CM_PACKET_DATA;
    rx0.service = RNIC_CM_SERVICE_RC;
    rx0.qpn = 11;
    rx0.psn = 0;
    rx0.payload_bytes = 4096;
    rx0.wire_bytes = 4160;
    rnic_dpi_rx_result rx_res{};
    require(rnic_dpi_rx_packet(dev, &rx0, now_ps, &rx_res) == RNIC_CM_OK, "rx0");
    snap();

    advance_to(8800000);
    rnic_dpi_packet rx_gap = rx0;
    rx_gap.psn = 2;
    require(
        rnic_dpi_rx_packet(dev, &rx_gap, now_ps, &rx_res) == RNIC_CM_OK
            && rx_res.outcome == RNIC_CM_RX_DISCARDED_OUT_OF_SEQUENCE,
        "rx gap NAK");
    snap();

    /* Inbound CNP frame at t = 9,000,000 ps. */
    advance_to(9000000);
    rnic_dpi_packet cnp{};
    cnp.kind = RNIC_CM_PACKET_CNP;
    cnp.qpn = 11;
    require(rnic_dpi_rx_packet(dev, &cnp, now_ps, &rx_res) == RNIC_CM_OK, "cnp");
    snap();

    /* Inbound NAK for PSN 1 on requester -> triggers go-back-N replay of PSNs 1..3. */
    advance_to(9200000);
    rnic_dpi_packet nak{};
    nak.kind = RNIC_CM_PACKET_NAK;
    nak.qpn = 11;
    nak.psn = 1;
    require(rnic_dpi_rx_packet(dev, &nak, now_ps, &rx_res) == RNIC_CM_OK, "nak");
    snap();

    const std::size_t before_retrans = issued.size();
    std::uint64_t next_ps = 0;
    while (issued.size() < before_retrans + 3
           && rnic_dpi_next_event_ps(dev, &next_ps) == RNIC_CM_OK) {
        if (next_ps > 40000000ULL) {
            break;
        }
        step_and_pop(next_ps);
    }
    require(issued.size() == 7, "E4 three packets retransmitted");

    advance_to(issued.back().issued_at_ps + 500000ULL);
    for (std::size_t idx = before_retrans; idx < issued.size(); ++idx) {
        for (std::uint32_t k :
             {static_cast<std::uint32_t>(RNIC_CM_EVENT_PACKET_TX_FINISHED),
              static_cast<std::uint32_t>(RNIC_CM_EVENT_PACKET_RX_ARRIVED),
              static_cast<std::uint32_t>(RNIC_CM_EVENT_PACKET_DELIVERED)}) {
            rnic_dpi_event_info ev{};
            ev.kind = k;
            ev.token = issued[idx].token;
            require(
                rnic_dpi_event(dev, &ev, now_ps) == RNIC_CM_OK,
                "E4 retrans wire");
            snap();
        }
    }

    /* Cumulative ACK for PSN 3 retires the WQE. */
    advance_to(now_ps + 100000ULL);
    rnic_dpi_packet ack{};
    ack.kind = RNIC_CM_PACKET_ACK;
    ack.qpn = 11;
    ack.psn = 3;
    require(
        rnic_dpi_rx_packet(dev, &ack, now_ps, &rx_res) == RNIC_CM_OK,
        "E4 ack");
    snap();

    const std::uint64_t poll_ps = now_ps + 5000000ULL;
    advance_to(poll_ps);
    uint32_t has_cqe = 0;
    rnic_dpi_cqe cqe{};
    require(
        rnic_dpi_poll_one(dev, now_ps, &has_cqe, &cqe) == RNIC_CM_OK
            && has_cqe == 1,
        "E4 poll completion");
    /* poll_one writes both `cqe ...` and `poll count=1` with identical counters. */
    snap(2);

    require(
        rnic_dpi_write_trace(dev, trace_path.string().c_str()) == RNIC_CM_OK,
        "E4 write trace");
    rnic_dpi_destroy(dev);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(
            argc == 3 && std::string(argv[1]) == "--scratch-dir",
            "usage: simllm_rnic_cmodel_dpi_replay_probe --scratch-dir <DIR>");
        const fs::path scratch(argv[2]);
        fs::create_directories(scratch);

        /* G4: ABI v1 C-facade struct sizes and trace writer parity. */
        const bool abi1_sizes_ok =
            sizeof(rnic_cm_config) == 80
            && sizeof(rnic_cm_event_info) == 24
            && sizeof(rnic_cm_rx_result) == 48
            && sizeof(rnic_cm_rx_service_config) == 48
            && sizeof(rnic_cm_cqe) == 72
            && sizeof(rnic_cm_packet) == 80
            && sizeof(rnic_cm_counter_set) == 216
            && sizeof(rnic_cm_nic_counter_set) == 392
            && sizeof(rnic_cm_profile) == 368;

        const fs::path g4_cm_trace = scratch / "g4_cm.trace";
        const fs::path g4_dpi_trace = scratch / "g4_dpi.trace";
        recordPacketizedTx("cx5_100g", 8, g4_cm_trace, false);
        recordPacketizedTx("cx5_100g", 8, g4_dpi_trace, true);
        const bool trace_writer_byte_identical =
            readBytes(g4_cm_trace) == readBytes(g4_dpi_trace);

        /* E1: ABI v1 flow-extent trace replay. */
        const fs::path e1_trace = scratch / "e1_abi1.trace";
        recordAbi1FlowExtent(e1_trace);
        rnic_dpi_replay_report e1_rep{};
        rnic_dpi_counter_set e1_dev{};
        rnic_dpi_nic_counter_set e1_nic{};
        const int32_t e1_rc = rnic_dpi_replay_trace_file(
            e1_trace.string().c_str(),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            &e1_rep,
            &e1_dev,
            &e1_nic);
        require(e1_rc == RNIC_CM_OK, "E1 replay rc");

        /* E2: ABI v2 packetized TX replay on cx5_100g and cx7_400g. */
        const fs::path e2_cx5_trace = scratch / "e2_cx5.trace";
        const fs::path e2_cx7_trace = scratch / "e2_cx7.trace";
        recordPacketizedTx("cx5_100g", 16, e2_cx5_trace);
        recordPacketizedTx("cx7_400g", 16, e2_cx7_trace);
        rnic_dpi_replay_report e2_cx5_rep{};
        rnic_dpi_counter_set e2_cx5_dev{};
        rnic_dpi_replay_report e2_cx7_rep{};
        rnic_dpi_counter_set e2_cx7_dev{};
        require(
            rnic_dpi_replay_trace_file(
                e2_cx5_trace.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &e2_cx5_rep,
                &e2_cx5_dev,
                nullptr)
                == RNIC_CM_OK,
            "E2 cx5 replay");
        require(
            rnic_dpi_replay_trace_file(
                e2_cx7_trace.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &e2_cx7_rep,
                &e2_cx7_dev,
                nullptr)
                == RNIC_CM_OK,
            "E2 cx7 replay");

        /* E3: Serialized RX service geometry replay from header alone. */
        const fs::path e3_trace = scratch / "e3_rx_serialized.trace";
        std::uint64_t e3_d1 = 0;
        std::uint64_t e3_d2 = 0;
        recordSerializedRxTrace(e3_trace, &e3_d1, &e3_d2);
        rnic_dpi_replay_report e3_rep{};
        rnic_dpi_nic_counter_set e3_nic{};
        require(
            rnic_dpi_replay_trace_file(
                e3_trace.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &e3_rep,
                nullptr,
                &e3_nic)
                == RNIC_CM_OK,
            "E3 replay");

        /* E4 + B3: Full duplex RC + NAK recovery + CC + PFC trace replay with
         * per-transaction 68-counter parity and 68-name lookup check. */
        const fs::path e4_trace = scratch / "e4_full_duplex.trace";
        rnic_dpi_profile_params e4_prof{};
        rnic_dpi_replay_options e4_opts{};
        std::vector<SnapshotPair> e4_live_snaps;
        recordFullDuplexCcPfcTrace(
            e4_trace, &e4_prof, &e4_opts, &e4_live_snaps);
        const auto e4_lines = splitLines(readBytes(e4_trace));
        require(
            e4_lines.size() == e4_live_snaps.size(),
            "E4 live snapshots count matches trace lines");

        void* e4_sess = rnic_dpi_replay_open(
            e4_trace.string().c_str(),
            &e4_opts,
            "cx5_100g_pfc",
            "cx5_100g",
            &e4_prof);
        require(e4_sess != nullptr, "E4 replay open");
        std::uint64_t e4_tx_counter_mismatches = 0;
        rnic_dpi_step_record e4_step{};
        rnic_dpi_replay_report e4_rep{};
        std::size_t step_idx = 0;
        while (true) {
            const int32_t s_rc =
                rnic_dpi_replay_step(e4_sess, &e4_step, &e4_rep);
            require(s_rc == RNIC_CM_OK, "E4 step rc");
            if (e4_step.at_eof != 0) {
                break;
            }
            require(step_idx < e4_live_snaps.size(), "E4 step bounds");
            const int32_t cmp_rc = rnic_dpi_replay_compare_dut(
                e4_sess,
                e4_step.timestamp_ps,
                &e4_live_snaps[step_idx].dev,
                &e4_live_snaps[step_idx].nic,
                &e4_rep);
            if (cmp_rc != RNIC_CM_OK) {
                ++e4_tx_counter_mismatches;
            }
            ++step_idx;
        }
        require(step_idx == e4_live_snaps.size(), "E4 stepped all lines");
        const SnapshotPair e4_final = e4_live_snaps.back();
        rnic_dpi_replay_close(e4_sess);

        /* B3: Query all 68 canonical counter names on a live E4 endpoint. */
        rnic_dpi_config b3_cfg{};
        b3_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        b3_cfg.qpn = 11;
        b3_cfg.source = 1;
        b3_cfg.policy_context_token = 11;
        b3_cfg.sq_depth = 16;
        b3_cfg.cq_depth = 32;
        b3_cfg.packetization = 1;
        b3_cfg.receive = 1;
        b3_cfg.congestion_control = 1;
        b3_cfg.max_inflight_wqes = 16;
        void* b3_dev =
            rnic_dpi_create("cx5_100g_pfc", "cx5_100g", &e4_prof, &b3_cfg);
        require(b3_dev != nullptr, "B3 create");
        rnic_dpi_event_info b3_rate{};
        b3_rate.kind = RNIC_CM_EVENT_RATE_UPDATED;
        b3_rate.token = 20000000000ULL;
        require(rnic_dpi_event(b3_dev, &b3_rate, 1000) == RNIC_CM_OK, "B3 ev");
        rnic_dpi_wqe b3_wqe{};
        b3_wqe.wr_id = 1;
        b3_wqe.destination = 2;
        b3_wqe.payload_bytes = 4096;
        b3_wqe.sge_count = 1;
        b3_wqe.signaled = 1;
        std::uint64_t b3_wid = 0;
        require(
            rnic_dpi_post(b3_dev, &b3_wqe, 1000, &b3_wid) == RNIC_CM_OK,
            "B3 post");
        rnic_dpi_doorbell_batch b3_db{};
        require(rnic_dpi_doorbell(b3_dev, 1000, &b3_db) == RNIC_CM_OK, "B3 db");
        std::uint64_t b3_ch = 0;
        require(
            rnic_dpi_progress(b3_dev, 2341000, &b3_ch) == RNIC_CM_OK,
            "B3 prog");
        rnic_dpi_counter_set b3_dev_cnt{};
        rnic_dpi_nic_counter_set b3_nic_cnt{};
        require(
            rnic_dpi_counters(b3_dev, &b3_dev_cnt) == RNIC_CM_OK
                && rnic_dpi_nic_counters(b3_dev, &b3_nic_cnt) == RNIC_CM_OK,
            "B3 struct counters");
        std::uint32_t b3_matched = 0;
        for (std::uint32_t idx = 0; idx < rnic_dpi_counter_count(); ++idx) {
            const char* cname = rnic_dpi_counter_name_at(idx);
            std::uint64_t by_name = 0;
            require(
                rnic_dpi_counter_by_name(b3_dev, cname, &by_name) == RNIC_CM_OK,
                std::string("B3 counter_by_name ") + cname);
            std::uint64_t from_struct = 0;
            if (idx < SIMLLM_RNIC_DPI_DEVICE_COUNTER_COUNT) {
                std::memcpy(
                    &from_struct,
                    reinterpret_cast<const char*>(&b3_dev_cnt) + 8 + idx * 8,
                    8);
            } else {
                const std::uint32_t nidx =
                    idx - SIMLLM_RNIC_DPI_DEVICE_COUNTER_COUNT;
                std::memcpy(
                    &from_struct,
                    reinterpret_cast<const char*>(&b3_nic_cnt) + 8 + nidx * 8,
                    8);
            }
            if (by_name == from_struct) {
                ++b3_matched;
            }
        }
        rnic_dpi_destroy(b3_dev);

        /* E5: 6 divergence classes x {single, paired with secondary fault at L+3} = 12 cases. */
        const auto base_lines = splitLines(readBytes(e2_cx5_trace));
        std::size_t doorbell_idx = 0;
        std::size_t pkt0_idx = 0;
        std::size_t cqe0_idx = 0;
        for (std::size_t i = 0; i < base_lines.size(); ++i) {
            if (doorbell_idx == 0
                && base_lines[i].find(" doorbell ") != std::string::npos) {
                doorbell_idx = i;
            }
            if (pkt0_idx == 0
                && base_lines[i].find(" packet token=1 ")
                    != std::string::npos) {
                pkt0_idx = i;
            }
            if (cqe0_idx == 0
                && base_lines[i].find(" cqe ") != std::string::npos) {
                cqe0_idx = i;
            }
        }
        require(
            doorbell_idx > 0 && pkt0_idx > 0 && cqe0_idx > 0,
            "E5 target lines located");

        std::uint64_t e5_exact_count = 0;
        std::uint64_t e5_max_err = 0;
        auto record_localization = [&](std::uint64_t expected_line,
                                       std::uint64_t actual_line) {
            const std::uint64_t err = expected_line > actual_line
                ? (expected_line - actual_line)
                : (actual_line - expected_line);
            e5_max_err = std::max(e5_max_err, err);
            if (err == 0) {
                ++e5_exact_count;
            }
        };

        auto inject_secondary = [](std::vector<std::string>& lines,
                                   std::size_t idx) {
            if (idx < lines.size()) {
                lines[idx] = "999999999999 bogus_secondary key=1";
            }
        };

        for (int paired = 0; paired < 2; ++paired) {
            /* 1: doorbell observed_at_ps +1 ps */
            {
                auto mut = base_lines;
                const std::size_t pos =
                    mut[doorbell_idx].find("observed_at_ps=");
                require(pos != std::string::npos, "E5 obs pos");
                const std::uint64_t orig =
                    std::stoull(mut[doorbell_idx].substr(pos + 15));
                mut[doorbell_idx] = mut[doorbell_idx].substr(0, pos + 15)
                    + std::to_string(orig + 1);
                if (paired) {
                    inject_secondary(mut, doorbell_idx + 3);
                }
                const fs::path p =
                    scratch / ("e5_ts_" + std::to_string(paired) + ".trace");
                writeBytes(p, joinLines(mut));
                rnic_dpi_replay_report rep{};
                require(
                    rnic_dpi_replay_trace_file(
                        p.string().c_str(),
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr,
                        &rep,
                        nullptr,
                        nullptr)
                        != RNIC_CM_OK,
                    "E5 ts fault detected");
                record_localization(doorbell_idx + 1, rep.first_diff_line);
            }
            /* 2: packet wire bytes +1 */
            {
                auto mut = base_lines;
                const std::size_t pos = mut[pkt0_idx].find("wire=4160");
                require(pos != std::string::npos, "E5 wire pos");
                mut[pkt0_idx].replace(pos, 9, "wire=4161");
                if (paired) {
                    inject_secondary(mut, pkt0_idx + 3);
                }
                const fs::path p =
                    scratch / ("e5_pkt_" + std::to_string(paired) + ".trace");
                writeBytes(p, joinLines(mut));
                rnic_dpi_replay_report rep{};
                require(
                    rnic_dpi_replay_trace_file(
                        p.string().c_str(),
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr,
                        &rep,
                        nullptr,
                        nullptr)
                        != RNIC_CM_OK,
                    "E5 pkt fault detected");
                record_localization(pkt0_idx + 1, rep.first_diff_line);
            }
            /* 3: CQE visible_at_ps +1 ps */
            {
                auto mut = base_lines;
                const std::size_t pos = mut[cqe0_idx].find("visible_at_ps=");
                require(pos != std::string::npos, "E5 vis pos");
                const std::uint64_t orig =
                    std::stoull(mut[cqe0_idx].substr(pos + 14));
                mut[cqe0_idx] =
                    mut[cqe0_idx].substr(0, pos + 14) + std::to_string(orig + 1);
                if (paired) {
                    inject_secondary(mut, cqe0_idx + 3);
                }
                const fs::path p =
                    scratch / ("e5_cqe_" + std::to_string(paired) + ".trace");
                writeBytes(p, joinLines(mut));
                rnic_dpi_replay_report rep{};
                require(
                    rnic_dpi_replay_trace_file(
                        p.string().c_str(),
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr,
                        &rep,
                        nullptr,
                        nullptr)
                        != RNIC_CM_OK,
                    "E5 cqe fault detected");
                record_localization(cqe0_idx + 1, rep.first_diff_line);
            }
            /* 4: trace claims an extra packet transition right after pkt0_idx
             * where the golden model has no emitted packet to pop */
            {
                auto mut = base_lines;
                const std::size_t ins_idx = pkt0_idx + 1;
                mut.insert(
                    mut.begin() + static_cast<std::ptrdiff_t>(ins_idx),
                    mut[pkt0_idx]);
                if (paired) {
                    inject_secondary(mut, ins_idx + 3);
                }
                const fs::path p =
                    scratch / ("e5_miss_" + std::to_string(paired) + ".trace");
                writeBytes(p, joinLines(mut));
                rnic_dpi_replay_report rep{};
                require(
                    rnic_dpi_replay_trace_file(
                        p.string().c_str(),
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr,
                        &rep,
                        nullptr,
                        nullptr)
                        != RNIC_CM_OK
                        && rep.diff_kind == RNIC_DPI_DIFF_MISSING_TRANSITION,
                    "E5 missing packet transition detected");
                record_localization(ins_idx + 1, rep.first_diff_line);
            }
            /* 5: inline counter assertion mismatch inserted after pkt0_idx */
            {
                auto mut = base_lines;
                const std::size_t sp = mut[pkt0_idx].find(' ');
                const std::string ts_str = mut[pkt0_idx].substr(0, sp);
                const std::size_t ins_idx = pkt0_idx + 1;
                mut.insert(
                    mut.begin() + static_cast<std::ptrdiff_t>(ins_idx),
                    ts_str + " counter tx_packets=99999");
                if (paired) {
                    inject_secondary(mut, ins_idx + 3);
                }
                const fs::path p =
                    scratch / ("e5_cnt_" + std::to_string(paired) + ".trace");
                writeBytes(p, joinLines(mut));
                rnic_dpi_replay_report rep{};
                require(
                    rnic_dpi_replay_trace_file(
                        p.string().c_str(),
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr,
                        &rep,
                        nullptr,
                        nullptr)
                        != RNIC_CM_OK
                        && rep.diff_kind == RNIC_DPI_DIFF_COUNTER,
                    "E5 inline counter fault detected");
                record_localization(ins_idx + 1, rep.first_diff_line);
            }
            /* 6: step-by-step DUT counter divergence at line 10 (and 13) */
            {
                void* s = rnic_dpi_replay_open(
                    e2_cx5_trace.string().c_str(),
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr);
                require(s != nullptr, "E5 dut open");
                rnic_dpi_step_record st{};
                rnic_dpi_replay_report sr{};
                std::uint64_t detected_line = 0;
                while (rnic_dpi_replay_step(s, &st, &sr) == RNIC_CM_OK
                       && st.at_eof == 0) {
                    rnic_dpi_counter_set dut_dev = st.counters;
                    if (st.line_number == 10
                        || (paired && st.line_number == 13)) {
                        dut_dev.tx_wire_bytes += 64;
                    }
                    if (rnic_dpi_replay_compare_dut(
                            s,
                            st.timestamp_ps,
                            &dut_dev,
                            &st.nic_counters,
                            &sr)
                        != RNIC_CM_OK) {
                        detected_line = sr.first_diff_line;
                        break;
                    }
                }
                rnic_dpi_replay_close(s);
                record_localization(10, detected_line);
            }
        }

        /* B1: 64-message packetized trace + 8 prefix cuts matching full-run state. */
        const fs::path b1_trace = scratch / "b1_64msg.trace";
        recordPacketizedTx("cx5_100g", 64, b1_trace);
        const auto b1_lines = splitLines(readBytes(b1_trace));
        require(b1_lines.size() >= 400, "B1 >= 400 lines");

        std::vector<SnapshotPair> b1_full_trajectory;
        {
            void* s = rnic_dpi_replay_open(
                b1_trace.string().c_str(), nullptr, nullptr, nullptr, nullptr);
            require(s != nullptr, "B1 full open");
            rnic_dpi_step_record st{};
            rnic_dpi_replay_report sr{};
            while (rnic_dpi_replay_step(s, &st, &sr) == RNIC_CM_OK
                   && st.at_eof == 0) {
                b1_full_trajectory.push_back(
                    SnapshotPair{st.counters, st.nic_counters});
            }
            rnic_dpi_replay_close(s);
        }
        require(
            b1_full_trajectory.size() == b1_lines.size(),
            "B1 full trajectory length");

        const std::size_t L_full = b1_lines.size();
        const std::vector<std::size_t> cuts = {
            1,
            3,
            L_full / 8,
            L_full / 4,
            (3 * L_full) / 8,
            L_full / 2,
            (3 * L_full) / 4,
            L_full};
        std::uint64_t b1_cuts_passed = 0;
        for (std::size_t k = 0; k < cuts.size(); ++k) {
            const std::size_t cut_len = cuts[k];
            std::vector<std::string> sub(
                b1_lines.begin(),
                b1_lines.begin() + static_cast<std::ptrdiff_t>(cut_len));
            const fs::path sub_path =
                scratch / ("b1_cut_" + std::to_string(k) + ".trace");
            writeBytes(sub_path, joinLines(sub));
            rnic_dpi_replay_report sub_rep{};
            SnapshotPair sub_end{};
            const int32_t sub_rc = rnic_dpi_replay_trace_file(
                sub_path.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &sub_rep,
                &sub_end.dev,
                &sub_end.nic);
            if (sub_rc == RNIC_CM_OK && sub_rep.first_diff_line == 0
                && sub_rep.lines_replayed == cut_len
                && sameCounters(sub_end, b1_full_trajectory[cut_len - 1])) {
                ++b1_cuts_passed;
            }
        }

        /* B2: 16-message open-loop trace is exact byte prefix of 64-message trace. */
        const fs::path b2_16_path = scratch / "b2_open_16.trace";
        const fs::path b2_64_path = scratch / "b2_open_64.trace";
        recordOpenLoopArrivalTrace(16, b2_16_path);
        recordOpenLoopArrivalTrace(64, b2_64_path);
        const std::string b2_16_bytes = readBytes(b2_16_path);
        const std::string b2_64_bytes = readBytes(b2_64_path);
        const bool b2_prefix_exact = !b2_16_bytes.empty()
            && b2_64_bytes.size() > b2_16_bytes.size()
            && b2_64_bytes.compare(0, b2_16_bytes.size(), b2_16_bytes) == 0;

        auto collect_traj = [](const fs::path& p) {
            std::vector<SnapshotPair> traj;
            void* s = rnic_dpi_replay_open(
                p.string().c_str(), nullptr, nullptr, nullptr, nullptr);
            require(s != nullptr, "B2 open");
            rnic_dpi_step_record st{};
            rnic_dpi_replay_report sr{};
            while (rnic_dpi_replay_step(s, &st, &sr) == RNIC_CM_OK
                   && st.at_eof == 0) {
                traj.push_back(SnapshotPair{st.counters, st.nic_counters});
            }
            rnic_dpi_replay_close(s);
            return traj;
        };
        const auto traj_16 = collect_traj(b2_16_path);
        const auto traj_64 = collect_traj(b2_64_path);
        std::uint64_t b2_mismatches = 0;
        for (std::size_t i = 0; i < traj_16.size(); ++i) {
            if (i >= traj_64.size() || !sameCounters(traj_16[i], traj_64[i])) {
                ++b2_mismatches;
            }
        }

        /* B4: Throughput and linear scaling over {64, 256, 1024} packetized messages. */
        const std::vector<std::uint64_t> b4_counts = {64, 256, 1024};
        std::vector<std::uint64_t> b4_lines;
        std::vector<double> b4_secs;
        bool b4_all_clean = true;
        double b4_total_sec = 0.0;
        for (std::uint64_t mc : b4_counts) {
            const fs::path p =
                scratch / ("b4_" + std::to_string(mc) + ".trace");
            recordPacketizedTx("cx5_100g", mc, p);
            rnic_dpi_replay_report rep{};
            rnic_dpi_counter_set dcnt{};
            const auto t0 = std::chrono::steady_clock::now();
            const int32_t rc = rnic_dpi_replay_trace_file(
                p.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &rep,
                &dcnt,
                nullptr);
            const auto t1 = std::chrono::steady_clock::now();
            const double sec =
                std::chrono::duration<double>(t1 - t0).count();
            b4_total_sec += sec;
            b4_lines.push_back(rep.lines_replayed);
            b4_secs.push_back(sec);
            if (rc != RNIC_CM_OK || rep.first_diff_line != 0
                || dcnt.tx_late_releases != 0 || dcnt.cqes_polled != mc) {
                b4_all_clean = false;
            }
        }
        const double per_line_64 =
            b4_secs[0] / static_cast<double>(std::max<std::uint64_t>(1, b4_lines[0]));
        const double per_line_1024 =
            b4_secs[2] / static_cast<double>(std::max<std::uint64_t>(1, b4_lines[2]));
        const double b4_per_line_ratio =
            per_line_64 > 0.0 ? (per_line_1024 / per_line_64) : 1.0;

        /* Refusal controls R1..R6. */
        /* R1: sha256 mismatch at line 1 */
        const fs::path r1_path = scratch / "r1.trace";
        writeBytes(
            r1_path,
            "0 create profile=cx5_100g "
            "sha256=ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff "
            "sq_depth=4 cq_depth=8 qpn=7 packetization=0\n");
        rnic_dpi_replay_report r1_rep{};
        const bool r1_ok =
            rnic_dpi_replay_trace_file(
                r1_path.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &r1_rep,
                nullptr,
                nullptr)
                != RNIC_CM_OK
            && r1_rep.diff_kind == RNIC_DPI_DIFF_HEADER
            && r1_rep.first_diff_line == 1;

        /* R2: malformed / unknown verb at line 3 */
        auto r2_lines = base_lines;
        r2_lines[2] = "100 unknown_verb foo=bar";
        const fs::path r2_path = scratch / "r2.trace";
        writeBytes(r2_path, joinLines(r2_lines));
        rnic_dpi_replay_report r2_rep{};
        const bool r2_ok =
            rnic_dpi_replay_trace_file(
                r2_path.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &r2_rep,
                nullptr,
                nullptr)
                == RNIC_CM_ERROR_ARGUMENT
            && r2_rep.diff_kind == RNIC_DPI_DIFF_PARSE
            && r2_rep.first_diff_line == 3;

        /* R3: non-monotonic stimulus timestamp at line 4 */
        const fs::path r3_path = scratch / "r3.trace";
        writeBytes(
            r3_path,
            base_lines[0] + "\n"
                + "5000 progress changes=0\n"
                + "6000 progress changes=0\n"
                + "5999 progress changes=0\n");
        rnic_dpi_replay_report r3_rep{};
        const bool r3_ok =
            rnic_dpi_replay_trace_file(
                r3_path.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &r3_rep,
                nullptr,
                nullptr)
                != RNIC_CM_OK
            && r3_rep.diff_kind == RNIC_DPI_DIFF_TIMESTAMP
            && r3_rep.first_diff_line == 4;

        /* R4: missing create header at line 1 */
        const fs::path r4_path = scratch / "r4.trace";
        writeBytes(r4_path, "0 progress changes=0\n");
        rnic_dpi_replay_report r4_rep{};
        const bool r4_ok =
            rnic_dpi_replay_trace_file(
                r4_path.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &r4_rep,
                nullptr,
                nullptr)
                != RNIC_CM_OK
            && r4_rep.diff_kind == RNIC_DPI_DIFF_HEADER
            && r4_rep.first_diff_line == 1;

        /* R5: unknown counter name and NULL handle fail closed */
        std::uint64_t r5_val = 77;
        const bool r5_null_ok =
            rnic_dpi_counter_by_name(nullptr, "posted_wqes", &r5_val)
            == RNIC_CM_ERROR_ARGUMENT;
        rnic_dpi_config r5_cfg{};
        r5_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        r5_cfg.qpn = 7;
        r5_cfg.policy_context_token = 1;
        r5_cfg.sq_depth = 4;
        r5_cfg.cq_depth = 8;
        void* r5_dev = rnic_dpi_create_preset("cx5_100g", &r5_cfg);
        require(r5_dev != nullptr, "R5 create");
        const bool r5_bad_name_ok =
            rnic_dpi_counter_by_name(r5_dev, "not_a_counter", &r5_val)
                == RNIC_CM_ERROR_ARGUMENT
            && r5_val == 77;
        rnic_dpi_destroy(r5_dev);
        const bool r5_ok = r5_null_ok && r5_bad_name_ok;

        /* R6: receive=0 unsupported rx_packet matches recorded refusal, rejects fake delivery */
        const fs::path r6_good_path = scratch / "r6_good.trace";
        writeBytes(
            r6_good_path,
            base_lines[0] + "\n1000 rx_packet psn=0 status=unsupported\n");
        rnic_dpi_replay_report r6_good_rep{};
        const bool r6_refusal_matches =
            rnic_dpi_replay_trace_file(
                r6_good_path.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &r6_good_rep,
                nullptr,
                nullptr)
                == RNIC_CM_OK
            && r6_good_rep.first_diff_line == 0;

        const fs::path r6_bad_path = scratch / "r6_bad.trace";
        writeBytes(
            r6_bad_path,
            base_lines[0]
                + "\n1000 rx_packet qpn=7 psn=0 bytes=64 wire=128 service=0 "
                  "outcome=0 reply=1 occupancy=64\n");
        rnic_dpi_replay_report r6_bad_rep{};
        const bool r6_fake_delivery_rejected =
            rnic_dpi_replay_trace_file(
                r6_bad_path.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &r6_bad_rep,
                nullptr,
                nullptr)
                != RNIC_CM_OK
            && r6_bad_rep.first_diff_line == 2;
        const bool r6_ok = r6_refusal_matches && r6_fake_delivery_rejected;

        const bool g6_conservation_ok =
            e1_dev.tx_late_releases == 0
            && e2_cx5_dev.tx_late_releases == 0
            && e2_cx7_dev.tx_late_releases == 0
            && e4_final.dev.tx_late_releases == 0
            && b4_all_clean;

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "{\n"
                  << "  \"guards\": {\n"
                  << "    \"abi1_sizes_ok\": " << (abi1_sizes_ok ? "true" : "false") << ",\n"
                  << "    \"trace_writer_byte_identical\": " << (trace_writer_byte_identical ? "true" : "false") << ",\n"
                  << "    \"zero_late_releases_and_conservation_ok\": " << (g6_conservation_ok ? "true" : "false") << "\n"
                  << "  },\n"
                  << "  \"exact_oracles\": {\n"
                  << "    \"E1\": {\n"
                  << "      \"first_diff_line\": " << e1_rep.first_diff_line << ",\n"
                  << "      \"lines_replayed\": " << e1_rep.lines_replayed << ",\n"
                  << "      \"posted_wqes\": " << e1_dev.posted_wqes << ",\n"
                  << "      \"doorbelled_wqes\": " << e1_dev.doorbelled_wqes << ",\n"
                  << "      \"network_delivered\": " << e1_dev.network_delivered << ",\n"
                  << "      \"cqes_polled\": " << e1_dev.cqes_polled << ",\n"
                  << "      \"sq_reclaimed_wqes\": " << e1_dev.sq_reclaimed_wqes << "\n"
                  << "    },\n"
                  << "    \"E2\": {\n"
                  << "      \"cx5_first_diff_line\": " << e2_cx5_rep.first_diff_line << ",\n"
                  << "      \"cx7_first_diff_line\": " << e2_cx7_rep.first_diff_line << ",\n"
                  << "      \"cx5_tx_packets\": " << e2_cx5_dev.tx_packets << ",\n"
                  << "      \"cx7_tx_packets\": " << e2_cx7_dev.tx_packets << ",\n"
                  << "      \"tx_payload_bytes\": " << e2_cx5_dev.tx_payload_bytes << ",\n"
                  << "      \"tx_wire_bytes\": " << e2_cx5_dev.tx_wire_bytes << ",\n"
                  << "      \"cqes_polled\": " << e2_cx5_dev.cqes_polled << ",\n"
                  << "      \"tx_late_releases\": " << (e2_cx5_dev.tx_late_releases + e2_cx7_dev.tx_late_releases) << "\n"
                  << "    },\n"
                  << "    \"E3\": {\n"
                  << "      \"first_diff_line\": " << e3_rep.first_diff_line << ",\n"
                  << "      \"first_deadline_ps\": " << e3_d1 << ",\n"
                  << "      \"second_deadline_ps\": " << e3_d2 << ",\n"
                  << "      \"rx_packets_delivered\": " << e3_nic.rx_packets_delivered << ",\n"
                  << "      \"final_occupancy_bytes\": " << e3_nic.rx_ingress_occupancy_bytes << "\n"
                  << "    },\n"
                  << "    \"E4\": {\n"
                  << "      \"first_diff_line\": " << e4_rep.first_diff_line << ",\n"
                  << "      \"lines_replayed\": " << e4_lines.size() << ",\n"
                  << "      \"per_transaction_counter_mismatches\": " << e4_tx_counter_mismatches << ",\n"
                  << "      \"out_of_sequence\": " << e4_final.nic.out_of_sequence << ",\n"
                  << "      \"tx_packets_retransmitted\": " << e4_final.nic.tx_packets_retransmitted << ",\n"
                  << "      \"rp_cnp_handled\": " << e4_final.nic.rp_cnp_handled << ",\n"
                  << "      \"rx_pause_ctrl_phy\": " << e4_final.nic.rx_pause_ctrl_phy << "\n"
                  << "    },\n"
                  << "    \"E5\": {\n"
                  << "      \"fault_cases_localized_exact\": " << e5_exact_count << ",\n"
                  << "      \"max_line_offset_error\": " << e5_max_err << "\n"
                  << "    }\n"
                  << "  },\n"
                  << "  \"behavioral\": {\n"
                  << "    \"B1\": {\n"
                  << "      \"full_trace_lines\": " << L_full << ",\n"
                  << "      \"prefix_cuts_passed\": " << b1_cuts_passed << "\n"
                  << "    },\n"
                  << "    \"B2\": {\n"
                  << "      \"short_trace_lines\": " << traj_16.size() << ",\n"
                  << "      \"long_trace_lines\": " << traj_64.size() << ",\n"
                  << "      \"prefix_byte_exact\": " << (b2_prefix_exact ? "true" : "false") << ",\n"
                  << "      \"trajectory_counter_mismatches\": " << b2_mismatches << "\n"
                  << "    },\n"
                  << "    \"B3\": {\n"
                  << "      \"matched_counter_names\": " << b3_matched << "\n"
                  << "    },\n"
                  << "    \"B4\": {\n"
                  << "      \"all_clean\": " << (b4_all_clean ? "true" : "false") << ",\n"
                  << "      \"total_wall_seconds\": " << b4_total_sec << ",\n"
                  << "      \"per_line_cost_ratio\": " << b4_per_line_ratio << ",\n"
                  << "      \"lines_64\": " << b4_lines[0] << ",\n"
                  << "      \"lines_256\": " << b4_lines[1] << ",\n"
                  << "      \"lines_1024\": " << b4_lines[2] << "\n"
                  << "    }\n"
                  << "  },\n"
                  << "  \"refusals\": {\n"
                  << "    \"R1\": " << (r1_ok ? "true" : "false") << ",\n"
                  << "    \"R2\": " << (r2_ok ? "true" : "false") << ",\n"
                  << "    \"R3\": " << (r3_ok ? "true" : "false") << ",\n"
                  << "    \"R4\": " << (r4_ok ? "true" : "false") << ",\n"
                  << "    \"R5\": " << (r5_ok ? "true" : "false") << ",\n"
                  << "    \"R6\": " << (r6_ok ? "true" : "false") << "\n"
                  << "  }\n"
                  << "}\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "cmodel_dpi_replay_probe failed: " << err.what() << '\n';
        return 1;
    }
}
