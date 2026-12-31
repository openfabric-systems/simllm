#include "simllm/rnic/rnic_cmodel_c.h"
#include "simllm/rnic/rnic_cmodel_dpi.h"
#include "simllm/rnic/rnic_hw_profile.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct GlobalConservationTracker {
    std::uint64_t cells_checked{0};
    std::uint64_t total_late_releases{0};
    bool all_byte_conserved{true};

    void record(
        std::uint64_t emitted_payload_bytes,
        std::uint64_t emitted_wire_bytes,
        const rnic_cm_counter_set& cset) {
        ++cells_checked;
        total_late_releases += cset.tx_late_releases;
        if (cset.tx_payload_bytes != emitted_payload_bytes
            || cset.tx_wire_bytes != emitted_wire_bytes) {
            all_byte_conserved = false;
        }
    }

    void recordDpi(
        std::uint64_t emitted_payload_bytes,
        std::uint64_t emitted_wire_bytes,
        const rnic_dpi_counter_set& cset) {
        ++cells_checked;
        total_late_releases += cset.tx_late_releases;
        if (cset.tx_payload_bytes != emitted_payload_bytes
            || cset.tx_wire_bytes != emitted_wire_bytes) {
            all_byte_conserved = false;
        }
    }
};

std::string joinPath(const std::string& dir, const std::string& leaf) {
    if (dir.empty()) {
        return leaf;
    }
    const char back = dir.back();
    if (back == '/' || back == '\\') {
        return dir + leaf;
    }
    return dir + '/' + leaf;
}

const char* stageName(std::uint32_t stage) {
    switch (stage) {
    case RNIC_CM_MEM_STAGE_QUEUE_PAGE_LIST:
        return "queue_page_list";
    case RNIC_CM_MEM_STAGE_MKEY:
        return "mkey";
    case RNIC_CM_MEM_STAGE_MPT:
        return "mpt";
    case RNIC_CM_MEM_STAGE_MTT:
        return "mtt";
    default:
        return "none";
    }
}

struct WqeSpec {
    std::uint64_t payload_bytes{0};
    std::uint32_t sge_count{1};
    std::uint8_t opcode{RNIC_CM_OPCODE_SEND};
    bool signaled{true};
};

struct StreamRunMetrics {
    std::uint64_t packets{0};
    std::uint64_t payload_bytes{0};
    std::uint64_t wire_bytes{0};
    std::uint64_t peak_inflight_packets{0};
    std::uint64_t peak_inflight_bytes{0};
    std::uint64_t peak_inflight_wqes{0};
    std::uint64_t first_issue_ps{0};
    std::uint64_t last_issue_ps{0};
    std::uint64_t last_completion_ps{0};
    std::uint64_t end_now_ps{0};
    std::vector<std::uint64_t> packet_headers;
    std::vector<std::uint64_t> packet_wire_bytes;
    std::vector<std::uint64_t> packet_offsets;
};

StreamRunMetrics runCmStreamOnDevice(
    rnic_cm_device* dev,
    const std::vector<WqeSpec>& wqes,
    std::uint64_t wire_rtt_ps,
    GlobalConservationTracker& tracker,
    bool reset_baseline = false,
    const rnic_cm_counter_set* baseline = nullptr,
    std::uint64_t start_now_ps = 0) {
    StreamRunMetrics out;
    const rnic_cm_counter_set base =
        (reset_baseline && baseline != nullptr) ? *baseline : rnic_cm_counter_set{};

    std::map<std::uint64_t, std::vector<std::uint64_t>> wire_due;
    std::size_t next_idx = 0;
    std::uint64_t expected_cqes = 0;
    for (const auto& w : wqes) {
        if (w.signaled) {
            ++expected_cqes;
        }
    }
    std::uint64_t polled_cqes = 0;
    std::uint64_t now_ps = start_now_ps;
    bool have_first = false;

    for (std::size_t guard = 0; guard < 500000; ++guard) {
        while (!wire_due.empty() && wire_due.begin()->first <= now_ps) {
            const std::uint64_t due_ps = wire_due.begin()->first;
            for (std::uint64_t tok : wire_due.begin()->second) {
                rnic_cm_event_info ev{};
                ev.token = tok;
                ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                if (rnic_cm_event(dev, &ev, due_ps) != RNIC_CM_OK) {
                    throw std::runtime_error("PACKET_TX_FINISHED failed");
                }
                ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                if (rnic_cm_event(dev, &ev, due_ps) != RNIC_CM_OK) {
                    throw std::runtime_error("PACKET_RX_ARRIVED failed");
                }
                ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                if (rnic_cm_event(dev, &ev, due_ps) != RNIC_CM_OK) {
                    throw std::runtime_error("PACKET_DELIVERED failed");
                }
            }
            wire_due.erase(wire_due.begin());
        }

        bool posted_any = false;
        while (next_idx < wqes.size()) {
            rnic_cm_wqe w{};
            w.wr_id = static_cast<std::uint64_t>(next_idx + 1);
            w.destination = 2;
            w.payload_bytes = wqes[next_idx].payload_bytes;
            w.sge_count = wqes[next_idx].sge_count;
            w.opcode = wqes[next_idx].opcode;
            w.signaled = wqes[next_idx].signaled ? 1u : 0u;
            std::uint64_t wid = 0;
            const int rc = rnic_cm_post(dev, &w, now_ps, &wid);
            if (rc == RNIC_CM_ERROR_SQ_FULL) {
                break;
            }
            if (rc != RNIC_CM_OK) {
                throw std::runtime_error("rnic_cm_post failed in stream");
            }
            ++next_idx;
            posted_any = true;
        }
        if (posted_any) {
            rnic_cm_doorbell_batch db{};
            if (rnic_cm_doorbell(dev, now_ps, &db) != RNIC_CM_OK) {
                throw std::runtime_error("rnic_cm_doorbell failed");
            }
        }

        std::uint64_t ch = 0;
        if (rnic_cm_progress(dev, now_ps, &ch) != RNIC_CM_OK) {
            throw std::runtime_error("rnic_cm_progress failed");
        }

        for (;;) {
            rnic_cm_packet batch[32]{};
            std::size_t cnt = 0;
            if (rnic_cm_tx_next(dev, batch, 32, &cnt) != RNIC_CM_OK) {
                throw std::runtime_error("rnic_cm_tx_next failed");
            }
            if (cnt == 0) {
                break;
            }
            for (std::size_t i = 0; i < cnt; ++i) {
                const auto& p = batch[i];
                if (!have_first) {
                    out.first_issue_ps = p.issued_at_ps;
                    have_first = true;
                }
                out.last_issue_ps = p.issued_at_ps;
                ++out.packets;
                out.payload_bytes += p.payload_bytes;
                out.wire_bytes += p.wire_bytes;
                out.packet_headers.push_back(p.wire_bytes - p.payload_bytes);
                out.packet_wire_bytes.push_back(p.wire_bytes);
                out.packet_offsets.push_back(p.payload_offset_bytes);
                wire_due[p.issued_at_ps + wire_rtt_ps].push_back(p.token);
            }
        }

        rnic_cm_counter_set cur{};
        if (rnic_cm_counters(dev, &cur) != RNIC_CM_OK) {
            throw std::runtime_error("rnic_cm_counters failed");
        }
        out.peak_inflight_packets =
            std::max(out.peak_inflight_packets, cur.tx_inflight_packets);
        out.peak_inflight_bytes =
            std::max(out.peak_inflight_bytes, cur.tx_inflight_bytes);
        out.peak_inflight_wqes =
            std::max(out.peak_inflight_wqes, cur.tx_inflight_wqes);

        for (;;) {
            rnic_cm_cqe cqes[32]{};
            std::size_t ccnt = 0;
            if (rnic_cm_poll(dev, cqes, 32, now_ps, &ccnt) != RNIC_CM_OK) {
                throw std::runtime_error("rnic_cm_poll failed");
            }
            if (ccnt == 0) {
                break;
            }
            for (std::size_t i = 0; i < ccnt; ++i) {
                ++polled_cqes;
                out.last_completion_ps = cqes[i].polled_at_ps;
            }
        }

        if (next_idx >= wqes.size() && polled_cqes >= expected_cqes
            && wire_due.empty()) {
            break;
        }

        std::uint64_t best_next = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t dev_next = 0;
        if (rnic_cm_next_event_ps(dev, &dev_next) == RNIC_CM_OK) {
            best_next = dev_next;
        }
        if (!wire_due.empty()) {
            best_next = std::min(best_next, wire_due.begin()->first);
        }
        if (best_next == std::numeric_limits<std::uint64_t>::max()) {
            if (next_idx < wqes.size()) {
                continue;
            }
            break;
        }
        if (best_next > now_ps) {
            now_ps = best_next;
        }
    }

    out.end_now_ps = now_ps;
    rnic_cm_counter_set end_cset{};
    rnic_cm_counters(dev, &end_cset);
    rnic_cm_counter_set delta = end_cset;
    delta.tx_payload_bytes -= base.tx_payload_bytes;
    delta.tx_wire_bytes -= base.tx_wire_bytes;
    delta.tx_late_releases -= base.tx_late_releases;
    tracker.record(out.payload_bytes, out.wire_bytes, delta);
    return out;
}

StreamRunMetrics runCmStreamFresh(
    const rnic_cm_profile& prof,
    const rnic_cm_config& cfg,
    const std::vector<WqeSpec>& wqes,
    std::uint64_t wire_rtt_ps,
    GlobalConservationTracker& tracker,
    const std::string& trace_out = std::string()) {
    rnic_cm_device* dev = rnic_cm_create(&prof, &cfg);
    if (dev == nullptr) {
        throw std::runtime_error("rnic_cm_create returned nullptr");
    }
    StreamRunMetrics metrics =
        runCmStreamOnDevice(dev, wqes, wire_rtt_ps, tracker);
    if (!trace_out.empty()) {
        if (rnic_cm_trace(dev, trace_out.c_str()) != RNIC_CM_OK) {
            rnic_cm_destroy(dev);
            throw std::runtime_error("rnic_cm_trace failed");
        }
    }
    rnic_cm_destroy(dev);
    return metrics;
}

StreamRunMetrics runDpiStreamOnDevice(
    void* dev,
    const std::vector<WqeSpec>& wqes,
    std::uint64_t wire_rtt_ps,
    GlobalConservationTracker& tracker,
    bool reset_baseline = false,
    const rnic_dpi_counter_set* baseline = nullptr,
    std::uint64_t start_now_ps = 0) {
    StreamRunMetrics out;
    const rnic_dpi_counter_set base =
        (reset_baseline && baseline != nullptr)
        ? *baseline
        : rnic_dpi_counter_set{};

    std::map<std::uint64_t, std::vector<std::uint64_t>> wire_due;
    std::size_t next_idx = 0;
    std::uint64_t expected_cqes = 0;
    for (const auto& w : wqes) {
        if (w.signaled) {
            ++expected_cqes;
        }
    }
    std::uint64_t polled_cqes = 0;
    std::uint64_t now_ps = start_now_ps;
    bool have_first = false;

    for (std::size_t guard = 0; guard < 500000; ++guard) {
        while (!wire_due.empty() && wire_due.begin()->first <= now_ps) {
            const std::uint64_t due_ps = wire_due.begin()->first;
            for (std::uint64_t tok : wire_due.begin()->second) {
                rnic_dpi_event_info ev{};
                ev.token = tok;
                ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                rnic_dpi_event(dev, &ev, due_ps);
                ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                rnic_dpi_event(dev, &ev, due_ps);
                ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                rnic_dpi_event(dev, &ev, due_ps);
            }
            wire_due.erase(wire_due.begin());
        }

        bool posted_any = false;
        while (next_idx < wqes.size()) {
            rnic_dpi_wqe w{};
            w.wr_id = static_cast<std::uint64_t>(next_idx + 1);
            w.destination = 2;
            w.payload_bytes = wqes[next_idx].payload_bytes;
            w.sge_count = wqes[next_idx].sge_count;
            w.opcode = wqes[next_idx].opcode;
            w.signaled = wqes[next_idx].signaled ? 1u : 0u;
            std::uint64_t wid = 0;
            const int32_t rc = rnic_dpi_post(dev, &w, now_ps, &wid);
            if (rc == RNIC_CM_ERROR_SQ_FULL) {
                break;
            }
            if (rc != RNIC_CM_OK) {
                throw std::runtime_error("rnic_dpi_post failed in stream");
            }
            ++next_idx;
            posted_any = true;
        }
        if (posted_any) {
            rnic_dpi_doorbell_batch db{};
            rnic_dpi_doorbell(dev, now_ps, &db);
        }

        std::uint64_t ch = 0;
        rnic_dpi_progress(dev, now_ps, &ch);

        for (;;) {
            std::uint32_t has_p = 0;
            rnic_dpi_packet p{};
            rnic_dpi_tx_pop_one(dev, &has_p, &p);
            if (has_p == 0) {
                break;
            }
            if (!have_first) {
                out.first_issue_ps = p.issued_at_ps;
                have_first = true;
            }
            out.last_issue_ps = p.issued_at_ps;
            ++out.packets;
            out.payload_bytes += p.payload_bytes;
            out.wire_bytes += p.wire_bytes;
            out.packet_headers.push_back(p.wire_bytes - p.payload_bytes);
            out.packet_wire_bytes.push_back(p.wire_bytes);
            out.packet_offsets.push_back(p.payload_offset_bytes);
            wire_due[p.issued_at_ps + wire_rtt_ps].push_back(p.token);
        }

        rnic_dpi_counter_set cur{};
        rnic_dpi_counters(dev, &cur);
        out.peak_inflight_packets =
            std::max(out.peak_inflight_packets, cur.tx_inflight_packets);
        out.peak_inflight_bytes =
            std::max(out.peak_inflight_bytes, cur.tx_inflight_bytes);
        out.peak_inflight_wqes =
            std::max(out.peak_inflight_wqes, cur.tx_inflight_wqes);

        for (;;) {
            std::uint32_t has_c = 0;
            rnic_dpi_cqe cqe{};
            rnic_dpi_poll_one(dev, now_ps, &has_c, &cqe);
            if (has_c == 0) {
                break;
            }
            ++polled_cqes;
            out.last_completion_ps = cqe.polled_at_ps;
        }

        if (next_idx >= wqes.size() && polled_cqes >= expected_cqes
            && wire_due.empty()) {
            break;
        }

        std::uint64_t best_next = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t dev_next = 0;
        if (rnic_dpi_next_event_ps(dev, &dev_next) == RNIC_CM_OK) {
            best_next = dev_next;
        }
        if (!wire_due.empty()) {
            best_next = std::min(best_next, wire_due.begin()->first);
        }
        if (best_next == std::numeric_limits<std::uint64_t>::max()) {
            if (next_idx < wqes.size()) {
                continue;
            }
            break;
        }
        if (best_next > now_ps) {
            now_ps = best_next;
        }
    }

    out.end_now_ps = now_ps;
    rnic_dpi_counter_set end_cset{};
    rnic_dpi_counters(dev, &end_cset);
    rnic_dpi_counter_set delta = end_cset;
    delta.tx_payload_bytes -= base.tx_payload_bytes;
    delta.tx_wire_bytes -= base.tx_wire_bytes;
    delta.tx_late_releases -= base.tx_late_releases;
    tracker.recordDpi(out.payload_bytes, out.wire_bytes, delta);
    return out;
}

bool strictlyIncreasing(const std::vector<double>& vals) {
    if (vals.size() < 2) {
        return false;
    }
    for (std::size_t i = 1; i < vals.size(); ++i) {
        if (!(vals[i] > vals[i - 1])) {
            return false;
        }
    }
    return true;
}

std::string jsonU64Vec(const std::vector<std::uint64_t>& v) {
    std::ostringstream os;
    os << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            os << ", ";
        }
        os << v[i];
    }
    os << "]";
    return os.str();
}

std::string jsonI64Vec(const std::vector<std::int64_t>& v) {
    std::ostringstream os;
    os << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            os << ", ";
        }
        os << v[i];
    }
    os << "]";
    return os.str();
}

std::string jsonDoubleVec(const std::vector<double>& v) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4) << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            os << ", ";
        }
        os << v[i];
    }
    os << "]";
    return os.str();
}

std::string jsonStrVec(const std::vector<std::string>& v) {
    std::ostringstream os;
    os << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            os << ", ";
        }
        os << "\"" << v[i] << "\"";
    }
    os << "]";
    return os.str();
}

}  // namespace

int main(int argc, char** argv) {
    std::string json_out;
    std::string work_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json-out" && i + 1 < argc) {
            json_out = argv[++i];
        } else if (arg == "--work-dir" && i + 1 < argc) {
            work_dir = argv[++i];
        } else {
            std::cerr << "usage: simllm_rnic_cmodel_facade_extensions_probe "
                         "--json-out <path> [--work-dir <dir>]\n";
            return 2;
        }
    }
    if (json_out.empty()) {
        std::cerr << "--json-out is required\n";
        return 2;
    }
    if (work_dir.empty()) {
        work_dir = ".";
    }

    try {
        GlobalConservationTracker tracker;

        rnic_cm_profile cx5{};
        rnic_cm_profile cx7{};
        if (rnic_cm_profile_preset("cx5_100g", &cx5) != RNIC_CM_OK
            || rnic_cm_profile_preset("cx7_400g", &cx7) != RNIC_CM_OK) {
            throw std::runtime_error("preset lookup failed");
        }

        // G3: struct sizes and named counter bijection.
        bool counter_names_match =
            (rnic_cm_counter_count() == 69u
             && rnic_dpi_counter_count() == 69u);
        for (std::uint32_t i = 0; i < 69u && counter_names_match; ++i) {
            const std::string cn = rnic_cm_counter_name(i);
            const std::string dn = rnic_dpi_counter_name_at(i);
            if (cn.empty() || cn != dn) {
                counter_names_match = false;
            }
        }
        const bool g3_native =
            counter_names_match
            && sizeof(rnic_cm_profile) == 368
            && sizeof(rnic_dpi_profile_params) == 304
            && sizeof(rnic_cm_config) == 80
            && sizeof(rnic_dpi_config) == 80
            && sizeof(rnic_cm_host_memory_config) == 32
            && sizeof(rnic_dpi_host_memory_config) == 32
            && sizeof(rnic_cm_counter_set) == 216
            && sizeof(rnic_dpi_counter_set) == 216
            && sizeof(rnic_cm_nic_counter_set) == 352
            && sizeof(rnic_dpi_nic_counter_set) == 352
            && sizeof(rnic_cm_memory_access_record) == 96
            && sizeof(rnic_dpi_memory_access_record) == 96
            && sizeof(rnic_cm_metadata_accounting_set) == 64
            && sizeof(rnic_dpi_metadata_accounting_set) == 64
            && sizeof(rnic_dpi_replay_options) == 72
            && sizeof(rnic_dpi_step_record) == 592;

        // G4: default flat profile sha256 and flat slice-B/C/D wire rows.
        char cx5_sha[65]{};
        char cx7_sha[65]{};
        rnic_cm_profile_sha256(&cx5, cx5_sha, sizeof(cx5_sha));
        rnic_cm_profile_sha256(&cx7, cx7_sha, sizeof(cx7_sha));
        const std::string native_cx5_sha =
            simllm::rnic::rnicHwProfileSha256(simllm::rnic::kConnectX5_100G);
        const std::string native_cx7_sha =
            simllm::rnic::rnicHwProfileSha256(simllm::rnic::kConnectX7_400G);
        const std::string cx5_json =
            simllm::rnic::renderRnicHwProfileJson(simllm::rnic::kConnectX5_100G);
        const std::string cx7_json =
            simllm::rnic::renderRnicHwProfileJson(simllm::rnic::kConnectX7_400G);

        rnic_cm_config base_cfg{};
        base_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        base_cfg.qpn = 7;
        base_cfg.policy_context_token = 1;
        base_cfg.sq_depth = 32;
        base_cfg.cq_depth = 64;
        base_cfg.packetization = 1;

        const StreamRunMetrics flat_ref5 = runCmStreamFresh(
            cx5,
            base_cfg,
            {WqeSpec{16384, 1, RNIC_CM_OPCODE_RDMA_WRITE, true}},
            cx5.wire_round_trip_floor_ps,
            tracker);
        const StreamRunMetrics flat_ref10 = runCmStreamFresh(
            cx5,
            base_cfg,
            {WqeSpec{1024, 2, RNIC_CM_OPCODE_SEND, true}},
            cx5.wire_round_trip_floor_ps,
            tracker);
        const StreamRunMetrics flat_1sge = runCmStreamFresh(
            cx5,
            base_cfg,
            {WqeSpec{1024, 1, RNIC_CM_OPCODE_SEND, true}},
            cx5.wire_round_trip_floor_ps,
            tracker);
        const bool g4_pass =
            cx5.exact_wire_headers == 0
            && cx7.exact_wire_headers == 0
            && std::string(cx5_sha) == native_cx5_sha
            && std::string(cx7_sha) == native_cx7_sha
            && cx5_json.find("exact_wire_headers") == std::string::npos
            && cx7_json.find("exact_wire_headers") == std::string::npos
            && cx5_json.find('.') == std::string::npos
            && cx7_json.find('.') == std::string::npos
            && flat_ref5.packets == 4
            && flat_ref5.wire_bytes == 16640
            && flat_ref10.packets == 1
            && flat_ref10.wire_bytes == 1088
            && flat_ref10.last_completion_ps == flat_1sge.last_completion_ps;

        // E1: in-flight packet window and named counter parity across K in {1,2,3,5}.
        const std::vector<std::uint64_t> e1_caps = {1, 2, 3, 5};
        bool e1_all_exact =
            (rnic_cm_counter_count() == 69u && rnic_dpi_counter_count() == 69u);
        std::uint64_t e1_terminal_inflight = 999;
        std::uint64_t e1_total_packets = 0;

        for (std::uint64_t cap : e1_caps) {
            // C facade arm.
            rnic_cm_config e1_cfg = base_cfg;
            e1_cfg.sq_depth = 8;
            e1_cfg.cq_depth = 16;
            e1_cfg.max_inflight_wqes = 4;
            e1_cfg.max_inflight_bytes = 65536;
            e1_cfg.max_inflight_packets = cap;
            rnic_cm_device* cdev = rnic_cm_create(&cx5, &e1_cfg);
            if (cdev == nullptr) {
                throw std::runtime_error("E1 cdev create failed");
            }
            for (std::uint64_t w = 1; w <= 4; ++w) {
                rnic_cm_wqe wqe{};
                wqe.wr_id = w;
                wqe.destination = 2;
                wqe.payload_bytes = 16384;
                wqe.sge_count = 1;
                wqe.signaled = 1;
                std::uint64_t wid = 0;
                rnic_cm_post(cdev, &wqe, 0, &wid);
            }
            rnic_cm_doorbell_batch db{};
            rnic_cm_doorbell(cdev, 0, &db);

            std::vector<rnic_cm_packet> withheld;
            std::uint64_t now_ps = 0;
            for (int guard = 0; guard < 64; ++guard) {
                std::uint64_t next_ps = 0;
                if (rnic_cm_next_event_ps(cdev, &next_ps) != RNIC_CM_OK) {
                    break;
                }
                now_ps = next_ps;
                std::uint64_t ch = 0;
                rnic_cm_progress(cdev, now_ps, &ch);
                rnic_cm_packet batch[16]{};
                std::size_t cnt = 0;
                rnic_cm_tx_next(cdev, batch, 16, &cnt);
                for (std::size_t j = 0; j < cnt; ++j) {
                    withheld.push_back(batch[j]);
                }
            }
            rnic_cm_counter_set cset{};
            rnic_cm_counters(cdev, &cset);
            std::uint64_t named_cm = 0;
            rnic_cm_counter(cdev, "tx_inflight_packets", &named_cm);
            const std::uint64_t exp_wqes = (cap + 3ULL) / 4ULL;
            if (withheld.size() != cap
                || cset.tx_inflight_packets != cap
                || named_cm != cap
                || cset.tx_inflight_bytes != 4096ULL * cap
                || cset.tx_inflight_wqes != exp_wqes) {
                e1_all_exact = false;
            }
            std::uint64_t cm_emitted_payload = 0;
            std::uint64_t cm_emitted_wire = 0;
            for (const auto& p : withheld) {
                cm_emitted_payload += p.payload_bytes;
                cm_emitted_wire += p.wire_bytes;
            }
            std::size_t cursor = 0;
            while (cursor < withheld.size()) {
                now_ps += 500000ULL;
                rnic_cm_event_info ev{};
                ev.token = withheld[cursor].token;
                ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                rnic_cm_event(cdev, &ev, now_ps);
                ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                rnic_cm_event(cdev, &ev, now_ps);
                ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                rnic_cm_event(cdev, &ev, now_ps);
                ++cursor;
                for (int guard = 0; guard < 16; ++guard) {
                    std::uint64_t next_ps = 0;
                    if (rnic_cm_next_event_ps(cdev, &next_ps) != RNIC_CM_OK) {
                        break;
                    }
                    now_ps = std::max(now_ps, next_ps);
                    std::uint64_t ch = 0;
                    rnic_cm_progress(cdev, now_ps, &ch);
                    rnic_cm_packet batch[16]{};
                    std::size_t cnt = 0;
                    rnic_cm_tx_next(cdev, batch, 16, &cnt);
                    for (std::size_t j = 0; j < cnt; ++j) {
                        withheld.push_back(batch[j]);
                        cm_emitted_payload += batch[j].payload_bytes;
                        cm_emitted_wire += batch[j].wire_bytes;
                    }
                }
            }
            rnic_cm_cqe cqes[8]{};
            std::size_t ccnt = 0;
            rnic_cm_poll(cdev, cqes, 8, now_ps + 100000ULL, &ccnt);
            rnic_cm_counters(cdev, &cset);
            tracker.record(cm_emitted_payload, cm_emitted_wire, cset);
            if (withheld.size() != 16 || ccnt != 4
                || cset.tx_inflight_packets != 0) {
                e1_all_exact = false;
            }
            e1_total_packets = static_cast<std::uint64_t>(withheld.size());
            e1_terminal_inflight = cset.tx_inflight_packets;
            rnic_cm_destroy(cdev);

            // DPI-C arm.
            rnic_dpi_config dcfg{};
            dcfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
            dcfg.qpn = 7;
            dcfg.policy_context_token = 1;
            dcfg.sq_depth = 8;
            dcfg.cq_depth = 16;
            dcfg.packetization = 1;
            dcfg.max_inflight_wqes = 4;
            dcfg.max_inflight_bytes = 65536;
            dcfg.max_inflight_packets = cap;
            void* ddev = rnic_dpi_create_preset("cx5_100g", &dcfg);
            if (ddev == nullptr) {
                throw std::runtime_error("E1 ddev create failed");
            }
            for (std::uint64_t w = 1; w <= 4; ++w) {
                rnic_dpi_wqe wqe{};
                wqe.wr_id = w;
                wqe.destination = 2;
                wqe.payload_bytes = 16384;
                wqe.sge_count = 1;
                wqe.signaled = 1;
                std::uint64_t wid = 0;
                rnic_dpi_post(ddev, &wqe, 0, &wid);
            }
            rnic_dpi_doorbell_batch ddb{};
            rnic_dpi_doorbell(ddev, 0, &ddb);

            std::vector<rnic_dpi_packet> dwithheld;
            std::uint64_t dnow = 0;
            for (int guard = 0; guard < 64; ++guard) {
                std::uint64_t next_ps = 0;
                if (rnic_dpi_next_event_ps(ddev, &next_ps) != RNIC_CM_OK) {
                    break;
                }
                dnow = next_ps;
                std::uint64_t ch = 0;
                rnic_dpi_progress(ddev, dnow, &ch);
                for (;;) {
                    std::uint32_t has_p = 0;
                    rnic_dpi_packet pkt{};
                    rnic_dpi_tx_pop_one(ddev, &has_p, &pkt);
                    if (has_p == 0) {
                        break;
                    }
                    dwithheld.push_back(pkt);
                }
            }
            rnic_dpi_counter_set dcset{};
            rnic_dpi_counters(ddev, &dcset);
            std::uint64_t named_dpi = 0;
            rnic_dpi_counter_by_name(ddev, "tx_inflight_packets", &named_dpi);
            if (dwithheld.size() != cap
                || dcset.tx_inflight_packets != cap
                || named_dpi != cap
                || dcset.tx_inflight_bytes != 4096ULL * cap
                || dcset.tx_inflight_wqes != exp_wqes) {
                e1_all_exact = false;
            }
            std::uint64_t dpi_payload = 0;
            std::uint64_t dpi_wire = 0;
            for (const auto& p : dwithheld) {
                dpi_payload += p.payload_bytes;
                dpi_wire += p.wire_bytes;
            }
            std::size_t dcur = 0;
            while (dcur < dwithheld.size()) {
                dnow += 500000ULL;
                rnic_dpi_event_info ev{};
                ev.token = dwithheld[dcur].token;
                ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                rnic_dpi_event(ddev, &ev, dnow);
                ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                rnic_dpi_event(ddev, &ev, dnow);
                ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                rnic_dpi_event(ddev, &ev, dnow);
                ++dcur;
                for (int guard = 0; guard < 16; ++guard) {
                    std::uint64_t next_ps = 0;
                    if (rnic_dpi_next_event_ps(ddev, &next_ps) != RNIC_CM_OK) {
                        break;
                    }
                    dnow = std::max(dnow, next_ps);
                    std::uint64_t ch = 0;
                    rnic_dpi_progress(ddev, dnow, &ch);
                    for (;;) {
                        std::uint32_t has_p = 0;
                        rnic_dpi_packet pkt{};
                        rnic_dpi_tx_pop_one(ddev, &has_p, &pkt);
                        if (has_p == 0) {
                            break;
                        }
                        dwithheld.push_back(pkt);
                        dpi_payload += pkt.payload_bytes;
                        dpi_wire += pkt.wire_bytes;
                    }
                }
            }
            std::uint64_t dcqes = 0;
            for (;;) {
                std::uint32_t has_c = 0;
                rnic_dpi_cqe cqe{};
                rnic_dpi_poll_one(ddev, dnow + 100000ULL, &has_c, &cqe);
                if (has_c == 0) {
                    break;
                }
                ++dcqes;
            }
            rnic_dpi_counters(ddev, &dcset);
            tracker.recordDpi(dpi_payload, dpi_wire, dcset);
            if (dwithheld.size() != 16 || dcqes != 4
                || dcset.tx_inflight_packets != 0) {
                e1_all_exact = false;
            }
            rnic_dpi_destroy(ddev);
        }

        // E2: exact RoCEv2 per-opcode and packet-position header table.
        rnic_cm_profile exact_cx5 = cx5;
        exact_cx5.exact_wire_headers = 1;
        rnic_cm_profile exact_cx7 = cx7;
        exact_cx7.exact_wire_headers = 1;

        const StreamRunMetrics e2_rc_send = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{8192, 1, RNIC_CM_OPCODE_SEND, true}},
            cx5.wire_round_trip_floor_ps, tracker);
        const StreamRunMetrics e2_rc_send_imm = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{8192, 1, RNIC_CM_OPCODE_SEND_WITH_IMM, true}},
            cx5.wire_round_trip_floor_ps, tracker);
        const StreamRunMetrics e2_rc_write_3 = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{12288, 1, RNIC_CM_OPCODE_RDMA_WRITE, true}},
            cx5.wire_round_trip_floor_ps, tracker);
        const StreamRunMetrics e2_rc_write_imm_1 = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{4096, 1, RNIC_CM_OPCODE_RDMA_WRITE_WITH_IMM, true}},
            cx5.wire_round_trip_floor_ps, tracker);
        const StreamRunMetrics e2_rc_write_imm_3 = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{12288, 1, RNIC_CM_OPCODE_RDMA_WRITE_WITH_IMM, true}},
            cx5.wire_round_trip_floor_ps, tracker);
        const StreamRunMetrics e2_ud_send = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{1024, 1, RNIC_CM_OPCODE_UD_SEND, true}},
            cx5.wire_round_trip_floor_ps, tracker);
        const StreamRunMetrics e2_ud_send_imm = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{1024, 1, RNIC_CM_OPCODE_UD_SEND_WITH_IMM, true}},
            cx5.wire_round_trip_floor_ps, tracker);

        // E3: ANOM-02 2 x 512 B SEND segmentation and REF-5 / REF-10 zero gap.
        const StreamRunMetrics e3_ref5_exact = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{16384, 1, RNIC_CM_OPCODE_RDMA_WRITE, true}},
            cx5.wire_round_trip_floor_ps, tracker);
        const StreamRunMetrics e3_ref10_exact = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{1024, 2, RNIC_CM_OPCODE_SEND, true}},
            cx5.wire_round_trip_floor_ps, tracker);
        const StreamRunMetrics e3_ctrl_1sge_send = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{1024, 1, RNIC_CM_OPCODE_SEND, true}},
            cx5.wire_round_trip_floor_ps, tracker);
        const StreamRunMetrics e3_ctrl_2sge_write = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{1024, 2, RNIC_CM_OPCODE_RDMA_WRITE, true}},
            cx5.wire_round_trip_floor_ps, tracker);
        const StreamRunMetrics e3_ctrl_2sge_2048 = runCmStreamFresh(
            exact_cx5, base_cfg,
            {WqeSpec{2048, 2, RNIC_CM_OPCODE_SEND, true}},
            cx5.wire_round_trip_floor_ps, tracker);

        const std::uint64_t ref5_rtl_wire = 16384ULL + 78ULL + 62ULL + 62ULL + 62ULL;
        const std::uint64_t ref10_rtl_wire = 2ULL * (512ULL + 62ULL);
        const std::uint64_t ref5_gap = e3_ref5_exact.wire_bytes >= ref5_rtl_wire
            ? (e3_ref5_exact.wire_bytes - ref5_rtl_wire)
            : (ref5_rtl_wire - e3_ref5_exact.wire_bytes);
        const std::uint64_t ref10_gap =
            (e3_ref10_exact.wire_bytes == ref10_rtl_wire
             && e3_ref10_exact.packet_offsets
                 == std::vector<std::uint64_t>{0ULL, 512ULL}
             && e3_ref10_exact.packet_wire_bytes
                 == std::vector<std::uint64_t>{574ULL, 574ULL})
            ? 0ULL
            : 1ULL;

        // E4 & G6: host-memory access ledger stage sequence and MttMpt/QpcIcm accounting.
        rnic_cm_config hm_ep_cfg = base_cfg;
        hm_ep_cfg.sq_depth = 8;
        hm_ep_cfg.cq_depth = 16;
        rnic_cm_host_memory_config hm_cfg{};
        hm_cfg.version = SIMLLM_RNIC_CM_HOST_MEMORY_VERSION;
        hm_cfg.mkey = 77;
        hm_cfg.data_allocation_id = 16;
        hm_cfg.page_size_bytes = 4096;
        hm_cfg.page_count = 2;
        rnic_cm_device* hm_dev =
            rnic_cm_create_with_host_memory(&cx5, &hm_ep_cfg, &hm_cfg);
        if (hm_dev == nullptr) {
            throw std::runtime_error("E4 hm_dev create failed");
        }
        {
            rnic_cm_wqe w{};
            w.wr_id = 1;
            w.destination = 2;
            w.payload_bytes = 64;
            w.sge_count = 1;
            w.signaled = 1;
            std::uint64_t wid = 0;
            if (rnic_cm_post_data_region(hm_dev, &w, 16, 77, 4096, 0, &wid)
                != RNIC_CM_OK) {
                throw std::runtime_error("E4 post_data_region failed");
            }
            rnic_cm_doorbell_batch db{};
            rnic_cm_doorbell(hm_dev, 0, &db);
            std::map<std::uint64_t, std::vector<std::uint64_t>> wire_due;
            std::uint64_t now_ps = 0;
            std::uint64_t em_pay = 0;
            std::uint64_t em_wire = 0;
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
                rnic_cm_packet p{};
                std::size_t cnt = 0;
                while (rnic_cm_tx_next(hm_dev, &p, 1, &cnt) == RNIC_CM_OK
                       && cnt == 1) {
                    em_pay += p.payload_bytes;
                    em_wire += p.wire_bytes;
                    wire_due[p.issued_at_ps + 10000ULL].push_back(p.token);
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
            rnic_cm_counter_set cset{};
            rnic_cm_counters(hm_dev, &cset);
            tracker.record(em_pay, em_wire, cset);
        }

        rnic_cm_counter_set before_cset{};
        rnic_cm_nic_counter_set before_nic{};
        rnic_cm_counters(hm_dev, &before_cset);
        rnic_cm_nic_counters(hm_dev, &before_nic);
        std::uint64_t before_next = 0;
        const int before_next_rc = rnic_cm_next_event_ps(hm_dev, &before_next);

        std::uint64_t e4_count = 0;
        rnic_cm_memory_access_count(hm_dev, &e4_count);
        rnic_cm_memory_access_record e4_r0{}, e4_r1{}, e4_r2{}, e4_r3{};
        rnic_cm_memory_access_at(hm_dev, 0, &e4_r0);
        rnic_cm_memory_access_at(hm_dev, 1, &e4_r1);
        rnic_cm_memory_access_at(hm_dev, 2, &e4_r2);
        rnic_cm_memory_access_at(hm_dev, 3, &e4_r3);
        rnic_cm_metadata_accounting_set e4_meta{};
        rnic_cm_metadata_accounting(hm_dev, &e4_meta);

        // Repeat queries for G6 read-only determinism.
        std::uint64_t e4_count_2 = 0;
        rnic_cm_memory_access_record e4_r2_again{};
        rnic_cm_metadata_accounting_set e4_meta_again{};
        rnic_cm_memory_access_count(hm_dev, &e4_count_2);
        rnic_cm_memory_access_at(hm_dev, 2, &e4_r2_again);
        rnic_cm_metadata_accounting(hm_dev, &e4_meta_again);

        rnic_cm_counter_set after_cset{};
        rnic_cm_nic_counter_set after_nic{};
        rnic_cm_counters(hm_dev, &after_cset);
        rnic_cm_nic_counters(hm_dev, &after_nic);
        std::uint64_t after_next = 0;
        const int after_next_rc = rnic_cm_next_event_ps(hm_dev, &after_next);
        rnic_cm_destroy(hm_dev);

        // Also run DPI-C arm of E4 & G6.
        rnic_dpi_config dhm_ep{};
        dhm_ep.version = SIMLLM_RNIC_CM_ABI_VERSION;
        dhm_ep.qpn = 7;
        dhm_ep.policy_context_token = 1;
        dhm_ep.sq_depth = 8;
        dhm_ep.cq_depth = 16;
        dhm_ep.packetization = 1;
        rnic_dpi_host_memory_config dhm_cfg{};
        dhm_cfg.version = SIMLLM_RNIC_CM_HOST_MEMORY_VERSION;
        dhm_cfg.mkey = 77;
        dhm_cfg.data_allocation_id = 16;
        dhm_cfg.page_size_bytes = 4096;
        dhm_cfg.page_count = 2;
        void* dhm_dev = rnic_dpi_create_preset_with_host_memory(
            "cx5_100g", &dhm_ep, &dhm_cfg);
        if (dhm_dev == nullptr) {
            throw std::runtime_error("E4 dhm_dev create failed");
        }
        {
            rnic_dpi_wqe w{};
            w.wr_id = 1;
            w.destination = 2;
            w.payload_bytes = 64;
            w.sge_count = 1;
            w.signaled = 1;
            std::uint64_t wid = 0;
            rnic_dpi_post_data_region(dhm_dev, &w, 16, 77, 4096, 0, &wid);
            rnic_dpi_doorbell_batch ddb{};
            rnic_dpi_doorbell(dhm_dev, 0, &ddb);
            std::map<std::uint64_t, std::vector<std::uint64_t>> wire_due;
            std::uint64_t now_ps = 0;
            std::uint64_t em_pay = 0;
            std::uint64_t em_wire = 0;
            std::uint32_t has_c = 0;
            rnic_dpi_cqe cqe{};
            for (int guard = 0; guard < 128 && has_c == 0; ++guard) {
                while (!wire_due.empty() && wire_due.begin()->first <= now_ps) {
                    const std::uint64_t due = wire_due.begin()->first;
                    for (std::uint64_t tok : wire_due.begin()->second) {
                        rnic_dpi_event_info ev{};
                        ev.token = tok;
                        ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                        rnic_dpi_event(dhm_dev, &ev, due);
                        ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                        rnic_dpi_event(dhm_dev, &ev, due);
                        ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                        rnic_dpi_event(dhm_dev, &ev, due);
                    }
                    wire_due.erase(wire_due.begin());
                }
                std::uint64_t ch = 0;
                rnic_dpi_progress(dhm_dev, now_ps, &ch);
                for (;;) {
                    std::uint32_t has_p = 0;
                    rnic_dpi_packet p{};
                    rnic_dpi_tx_pop_one(dhm_dev, &has_p, &p);
                    if (has_p == 0) {
                        break;
                    }
                    em_pay += p.payload_bytes;
                    em_wire += p.wire_bytes;
                    wire_due[p.issued_at_ps + 10000ULL].push_back(p.token);
                }
                rnic_dpi_poll_one(dhm_dev, now_ps, &has_c, &cqe);
                if (has_c != 0) {
                    break;
                }
                std::uint64_t best = std::numeric_limits<std::uint64_t>::max();
                std::uint64_t next_ps = 0;
                if (rnic_dpi_next_event_ps(dhm_dev, &next_ps) == RNIC_CM_OK) {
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
            rnic_dpi_counter_set dcset{};
            rnic_dpi_counters(dhm_dev, &dcset);
            tracker.recordDpi(em_pay, em_wire, dcset);
        }
        std::uint64_t dpi_e4_cnt = 0;
        rnic_dpi_memory_access_record dpi_e4_r2{};
        rnic_dpi_metadata_accounting_set dpi_e4_meta{};
        rnic_dpi_memory_access_count(dhm_dev, &dpi_e4_cnt);
        rnic_dpi_memory_access_at(dhm_dev, 2, &dpi_e4_r2);
        rnic_dpi_metadata_accounting(dhm_dev, &dpi_e4_meta);
        rnic_dpi_destroy(dhm_dev);

        const bool e4_order_exact =
            e4_count == 4
            && dpi_e4_cnt == 4
            && e4_r0.object_kind == RNIC_CM_MEM_OBJ_SQ_RING
            && e4_r0.stage_count == 1
            && e4_r0.stage_0 == RNIC_CM_MEM_STAGE_QUEUE_PAGE_LIST
            && e4_r1.object_kind == RNIC_CM_MEM_OBJ_QPC_ICM
            && e4_r1.stage_count == 0
            && e4_r2.object_kind == RNIC_CM_MEM_OBJ_DATA_REGION
            && e4_r3.object_kind == RNIC_CM_MEM_OBJ_CQ_RING
            && e4_r3.stage_count == 1
            && e4_r3.stage_0 == RNIC_CM_MEM_STAGE_QUEUE_PAGE_LIST
            && std::memcmp(&e4_r2, &dpi_e4_r2, sizeof(e4_r2)) == 0
            && std::memcmp(&e4_meta, &dpi_e4_meta, sizeof(e4_meta)) == 0;

        const bool g6_pass =
            e4_order_exact
            && e4_count == e4_count_2
            && std::memcmp(&e4_r2, &e4_r2_again, sizeof(e4_r2)) == 0
            && std::memcmp(&e4_meta, &e4_meta_again, sizeof(e4_meta)) == 0
            && std::memcmp(&before_cset, &after_cset, sizeof(before_cset)) == 0
            && std::memcmp(&before_nic, &after_nic, sizeof(before_nic)) == 0
            && before_next_rc == after_next_rc
            && before_next == after_next;

        std::vector<std::string> e4_stages;
        if (e4_r2.stage_count >= 1) {
            e4_stages.push_back(stageName(e4_r2.stage_0));
        }
        if (e4_r2.stage_count >= 2) {
            e4_stages.push_back(stageName(e4_r2.stage_1));
        }
        if (e4_r2.stage_count >= 3) {
            e4_stages.push_back(stageName(e4_r2.stage_2));
        }

        // E5: DPI trace replay round-trip with 69 counters and exact headers.
        const std::string e5_trace_path =
            joinPath(work_dir, "e5_facade_extensions.trace");
        rnic_cm_config e5_cfg = base_cfg;
        e5_cfg.sq_depth = 16;
        e5_cfg.cq_depth = 32;
        e5_cfg.trace_enabled = 1;
        e5_cfg.max_inflight_packets = 2;
        const std::vector<WqeSpec> e5_wqes = {
            WqeSpec{8192, 1, RNIC_CM_OPCODE_SEND, true},
            WqeSpec{8192, 1, RNIC_CM_OPCODE_SEND_WITH_IMM, true},
            WqeSpec{12288, 1, RNIC_CM_OPCODE_RDMA_WRITE, true},
            WqeSpec{12288, 1, RNIC_CM_OPCODE_RDMA_WRITE_WITH_IMM, true},
            WqeSpec{1024, 1, RNIC_CM_OPCODE_UD_SEND, true},
            WqeSpec{1024, 2, RNIC_CM_OPCODE_SEND, true},
        };
        runCmStreamFresh(
            exact_cx5,
            e5_cfg,
            e5_wqes,
            cx5.wire_round_trip_floor_ps + 500000ULL,
            tracker,
            e5_trace_path);

        rnic_dpi_profile_params dpi_exact_cx5{};
        rnic_dpi_profile_preset("cx5_100g", &dpi_exact_cx5);
        dpi_exact_cx5.exact_wire_headers = 1;
        rnic_dpi_replay_options e5_opts{};
        e5_opts.version = SIMLLM_RNIC_DPI_ABI_VERSION;
        e5_opts.use_caller_profile = 1;
        e5_opts.has_config_overrides = 1;
        e5_opts.policy_context_token = 1;
        e5_opts.max_inflight_packets = 2;

        rnic_dpi_replay_report e5_file_rep{};
        rnic_dpi_counter_set e5_file_dev{};
        rnic_dpi_nic_counter_set e5_file_nic{};
        const int32_t e5_file_rc = rnic_dpi_replay_trace_file(
            e5_trace_path.c_str(),
            &e5_opts,
            "caller",
            "",
            &dpi_exact_cx5,
            &e5_file_rep,
            &e5_file_dev,
            &e5_file_nic);

        std::uint64_t e5_step_mismatches = 0;
        void* e5_sess = rnic_dpi_replay_open(
            e5_trace_path.c_str(),
            &e5_opts,
            "caller",
            "",
            &dpi_exact_cx5);
        if (e5_sess == nullptr || e5_file_rc != RNIC_CM_OK) {
            ++e5_step_mismatches;
        } else {
            rnic_dpi_step_record step_rec{};
            rnic_dpi_replay_report step_rep{};
            while (rnic_dpi_replay_step(e5_sess, &step_rec, &step_rep)
                       == RNIC_CM_OK
                   && step_rec.at_eof == 0) {
                if (rnic_dpi_replay_compare_dut(
                        e5_sess,
                        step_rec.timestamp_ps,
                        &step_rec.counters,
                        &step_rec.nic_counters,
                        &step_rep)
                    != RNIC_CM_OK) {
                    ++e5_step_mismatches;
                }
            }
            if (step_rep.first_diff_line != 0) {
                ++e5_step_mismatches;
            }
            rnic_dpi_replay_close(e5_sess);
        }

        // B1: two-axis sweep over window limit axes (wqes, bytes, packets).
        const std::vector<WqeSpec> b1_wqes(
            32, WqeSpec{8192, 1, RNIC_CM_OPCODE_SEND, true});
        const std::uint64_t b1_rtt_ps =
            cx5.wire_round_trip_floor_ps + 500000ULL;

        const std::vector<std::uint64_t> b1_wqe_caps = {1, 2, 4};
        std::vector<double> b1_wqe_goodput_gbps;
        std::vector<std::uint64_t> b1_wqe_peaks;
        bool b1_bounds_held = true;
        for (std::uint64_t wcap : b1_wqe_caps) {
            rnic_cm_config cfg = base_cfg;
            cfg.sq_depth = 32;
            cfg.cq_depth = 64;
            cfg.max_inflight_wqes = wcap;
            cfg.max_inflight_bytes = 0;
            cfg.max_inflight_packets = 0;
            const StreamRunMetrics m =
                runCmStreamFresh(cx5, cfg, b1_wqes, b1_rtt_ps, tracker);
            const double gbps = static_cast<double>(m.payload_bytes) * 8.0
                * 1000.0 / static_cast<double>(m.last_completion_ps);
            b1_wqe_goodput_gbps.push_back(gbps);
            b1_wqe_peaks.push_back(m.peak_inflight_packets);
            if (m.peak_inflight_wqes > wcap
                || m.peak_inflight_packets > wcap * 2ULL) {
                b1_bounds_held = false;
            }
        }

        const std::vector<std::uint64_t> b1_byte_caps = {4096, 8192, 16384};
        std::vector<double> b1_byte_goodput_gbps;
        std::vector<std::uint64_t> b1_byte_peaks;
        for (std::uint64_t bcap : b1_byte_caps) {
            rnic_cm_config cfg = base_cfg;
            cfg.sq_depth = 32;
            cfg.cq_depth = 64;
            cfg.max_inflight_wqes = 32;
            cfg.max_inflight_bytes = bcap;
            cfg.max_inflight_packets = 0;
            const StreamRunMetrics m =
                runCmStreamFresh(cx5, cfg, b1_wqes, b1_rtt_ps, tracker);
            const double gbps = static_cast<double>(m.payload_bytes) * 8.0
                * 1000.0 / static_cast<double>(m.last_completion_ps);
            b1_byte_goodput_gbps.push_back(gbps);
            b1_byte_peaks.push_back(m.peak_inflight_packets);
            if (m.peak_inflight_bytes > bcap
                || m.peak_inflight_packets > bcap / 4096ULL) {
                b1_bounds_held = false;
            }
        }

        const std::vector<std::uint64_t> b1_pkt_caps = {1, 2, 4, 8};
        std::vector<double> b1_pkt_goodput_gbps;
        std::vector<std::uint64_t> b1_pkt_peaks;
        for (std::uint64_t pcap : b1_pkt_caps) {
            rnic_cm_config cfg = base_cfg;
            cfg.sq_depth = 32;
            cfg.cq_depth = 64;
            cfg.max_inflight_wqes = 32;
            cfg.max_inflight_bytes = 0;
            cfg.max_inflight_packets = pcap;
            const StreamRunMetrics m =
                runCmStreamFresh(cx5, cfg, b1_wqes, b1_rtt_ps, tracker);
            const double gbps = static_cast<double>(m.payload_bytes) * 8.0
                * 1000.0 / static_cast<double>(m.last_completion_ps);
            b1_pkt_goodput_gbps.push_back(gbps);
            b1_pkt_peaks.push_back(m.peak_inflight_packets);
            if (m.peak_inflight_packets > pcap) {
                b1_bounds_held = false;
            }
        }

        const bool b1_strict =
            b1_bounds_held
            && strictlyIncreasing(b1_wqe_goodput_gbps)
            && strictlyIncreasing(b1_byte_goodput_gbps)
            && strictlyIncreasing(b1_pkt_goodput_gbps);

        // B2: dynamic per-scenario set_inflight_limits parity on C and DPI-C.
        struct LimitTriple {
            std::uint64_t wqes;
            std::uint64_t bytes;
            std::uint64_t pkts;
        };
        const std::vector<LimitTriple> b2_triples = {
            {1, 0, 1},
            {2, 8192, 2},
            {4, 0, 6},
        };
        const std::vector<WqeSpec> b2_wqes(
            8, WqeSpec{8192, 1, RNIC_CM_OPCODE_SEND, true});

        rnic_cm_config b2_reuse_cfg = base_cfg;
        b2_reuse_cfg.sq_depth = 16;
        b2_reuse_cfg.cq_depth = 32;
        rnic_cm_device* b2_cm_dev = rnic_cm_create(&cx5, &b2_reuse_cfg);

        rnic_dpi_config b2_dpi_cfg{};
        b2_dpi_cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        b2_dpi_cfg.qpn = 7;
        b2_dpi_cfg.policy_context_token = 1;
        b2_dpi_cfg.sq_depth = 16;
        b2_dpi_cfg.cq_depth = 32;
        b2_dpi_cfg.packetization = 1;
        void* b2_dpi_dev = rnic_dpi_create_preset("cx5_100g", &b2_dpi_cfg);

        if (b2_cm_dev == nullptr || b2_dpi_dev == nullptr) {
            throw std::runtime_error("B2 endpoint creation failed");
        }

        std::vector<std::uint64_t> b2_cm_peaks;
        std::vector<std::uint64_t> b2_dpi_peaks;
        std::uint64_t b2_max_span_residual_ps = 0;
        std::uint64_t b2_cm_cursor_ps = 0;
        std::uint64_t b2_dpi_cursor_ps = 0;
        for (const auto& t : b2_triples) {
            if (rnic_cm_set_inflight_limits(b2_cm_dev, t.wqes, t.bytes, t.pkts)
                    != RNIC_CM_OK
                || rnic_dpi_set_inflight_limits(
                       b2_dpi_dev, t.wqes, t.bytes, t.pkts)
                    != RNIC_CM_OK) {
                throw std::runtime_error("B2 set_inflight_limits failed");
            }
            rnic_cm_counter_set cm_base{};
            rnic_cm_counters(b2_cm_dev, &cm_base);
            const StreamRunMetrics reuse_cm = runCmStreamOnDevice(
                b2_cm_dev,
                b2_wqes,
                b1_rtt_ps,
                tracker,
                true,
                &cm_base,
                b2_cm_cursor_ps);
            b2_cm_cursor_ps = reuse_cm.end_now_ps + 10000000ULL;

            rnic_dpi_counter_set dpi_base{};
            rnic_dpi_counters(b2_dpi_dev, &dpi_base);
            const StreamRunMetrics reuse_dpi = runDpiStreamOnDevice(
                b2_dpi_dev,
                b2_wqes,
                b1_rtt_ps,
                tracker,
                true,
                &dpi_base,
                b2_dpi_cursor_ps);
            b2_dpi_cursor_ps = reuse_dpi.end_now_ps + 10000000ULL;

            rnic_cm_config fresh_cfg = b2_reuse_cfg;
            fresh_cfg.max_inflight_wqes = t.wqes;
            fresh_cfg.max_inflight_bytes = t.bytes;
            fresh_cfg.max_inflight_packets = t.pkts;
            const StreamRunMetrics fresh_cm =
                runCmStreamFresh(cx5, fresh_cfg, b2_wqes, b1_rtt_ps, tracker);

            const std::uint64_t span_reuse_cm =
                reuse_cm.last_issue_ps - reuse_cm.first_issue_ps;
            const std::uint64_t span_reuse_dpi =
                reuse_dpi.last_issue_ps - reuse_dpi.first_issue_ps;
            const std::uint64_t span_fresh =
                fresh_cm.last_issue_ps - fresh_cm.first_issue_ps;

            const std::uint64_t diff_cm = span_reuse_cm >= span_fresh
                ? (span_reuse_cm - span_fresh)
                : (span_fresh - span_reuse_cm);
            const std::uint64_t diff_dpi = span_reuse_dpi >= span_fresh
                ? (span_reuse_dpi - span_fresh)
                : (span_fresh - span_reuse_dpi);
            b2_max_span_residual_ps =
                std::max(b2_max_span_residual_ps, std::max(diff_cm, diff_dpi));
            b2_cm_peaks.push_back(reuse_cm.peak_inflight_packets);
            b2_dpi_peaks.push_back(reuse_dpi.peak_inflight_packets);
        }
        rnic_cm_destroy(b2_cm_dev);
        rnic_dpi_destroy(b2_dpi_dev);

        // B3: MTU x opcode exact vs flat wire overhead sweep for 16,384 B message.
        const std::vector<std::uint64_t> b3_mtus = {512, 1024, 2048, 4096};
        std::vector<std::int64_t> b3_send_deltas;
        std::vector<std::int64_t> b3_write_deltas;
        std::vector<std::int64_t> b3_write_imm_deltas;
        std::vector<std::uint64_t> b3_send_exact_wires;
        std::vector<std::uint64_t> b3_write_exact_wires;
        std::vector<std::uint64_t> b3_write_imm_exact_wires;

        for (std::uint64_t mtu : b3_mtus) {
            rnic_cm_config mcfg = base_cfg;
            mcfg.mtu_bytes = mtu;

            const StreamRunMetrics send_ex = runCmStreamFresh(
                exact_cx5, mcfg,
                {WqeSpec{16384, 1, RNIC_CM_OPCODE_SEND, true}},
                cx5.wire_round_trip_floor_ps, tracker);
            const StreamRunMetrics send_fl = runCmStreamFresh(
                cx5, mcfg,
                {WqeSpec{16384, 1, RNIC_CM_OPCODE_SEND, true}},
                cx5.wire_round_trip_floor_ps, tracker);

            const StreamRunMetrics wr_ex = runCmStreamFresh(
                exact_cx5, mcfg,
                {WqeSpec{16384, 1, RNIC_CM_OPCODE_RDMA_WRITE, true}},
                cx5.wire_round_trip_floor_ps, tracker);
            const StreamRunMetrics wr_fl = runCmStreamFresh(
                cx5, mcfg,
                {WqeSpec{16384, 1, RNIC_CM_OPCODE_RDMA_WRITE, true}},
                cx5.wire_round_trip_floor_ps, tracker);

            const StreamRunMetrics wri_ex = runCmStreamFresh(
                exact_cx5, mcfg,
                {WqeSpec{16384, 1, RNIC_CM_OPCODE_RDMA_WRITE_WITH_IMM, true}},
                cx5.wire_round_trip_floor_ps, tracker);
            const StreamRunMetrics wri_fl = runCmStreamFresh(
                cx5, mcfg,
                {WqeSpec{16384, 1, RNIC_CM_OPCODE_RDMA_WRITE_WITH_IMM, true}},
                cx5.wire_round_trip_floor_ps, tracker);

            b3_send_exact_wires.push_back(send_ex.wire_bytes);
            b3_write_exact_wires.push_back(wr_ex.wire_bytes);
            b3_write_imm_exact_wires.push_back(wri_ex.wire_bytes);
            b3_send_deltas.push_back(
                static_cast<std::int64_t>(send_ex.wire_bytes)
                - static_cast<std::int64_t>(send_fl.wire_bytes));
            b3_write_deltas.push_back(
                static_cast<std::int64_t>(wr_ex.wire_bytes)
                - static_cast<std::int64_t>(wr_fl.wire_bytes));
            b3_write_imm_deltas.push_back(
                static_cast<std::int64_t>(wri_ex.wire_bytes)
                - static_cast<std::int64_t>(wri_fl.wire_bytes));
        }

        bool b3_wire_rises_as_mtu_decreases = true;
        for (std::size_t i = 1; i < b3_mtus.size(); ++i) {
            if (!(b3_send_exact_wires[i - 1] > b3_send_exact_wires[i]
                  && b3_write_exact_wires[i - 1] > b3_write_exact_wires[i]
                  && b3_write_imm_exact_wires[i - 1]
                      > b3_write_imm_exact_wires[i])) {
                b3_wire_rises_as_mtu_decreases = false;
            }
        }

        // B4: ANOM-02 256 x 1,024 B streaming shift on cx5_100g.
        rnic_cm_config b4_cfg = base_cfg;
        b4_cfg.sq_depth = 64;
        b4_cfg.cq_depth = 128;
        const StreamRunMetrics b4_1sge_send = runCmStreamFresh(
            exact_cx5, b4_cfg,
            std::vector<WqeSpec>(256, WqeSpec{1024, 1, RNIC_CM_OPCODE_SEND, true}),
            100000ULL, tracker);
        const StreamRunMetrics b4_2sge_send = runCmStreamFresh(
            exact_cx5, b4_cfg,
            std::vector<WqeSpec>(256, WqeSpec{1024, 2, RNIC_CM_OPCODE_SEND, true}),
            100000ULL, tracker);
        const StreamRunMetrics b4_2sge_write = runCmStreamFresh(
            exact_cx5, b4_cfg,
            std::vector<WqeSpec>(
                256, WqeSpec{1024, 2, RNIC_CM_OPCODE_RDMA_WRITE, true}),
            100000ULL, tracker);

        // B5: host-memory batch B in {1,2,4,8} x page_size in {4096, 2097152}
        // across both C facade and DPI-C.
        const std::vector<std::uint64_t> b5_pages = {4096ULL, 2097152ULL};
        const std::vector<std::uint64_t> b5_batches = {1, 2, 4, 8};
        bool b5_all_exact = true;
        for (std::uint64_t psz : b5_pages) {
            for (std::uint64_t batch_b : b5_batches) {
                rnic_cm_config ep_c = base_cfg;
                ep_c.sq_depth = 16;
                ep_c.cq_depth = 32;
                rnic_cm_host_memory_config hmc{};
                hmc.version = SIMLLM_RNIC_CM_HOST_MEMORY_VERSION;
                hmc.mkey = 91;
                hmc.data_allocation_id = 20;
                hmc.page_size_bytes = psz;
                hmc.page_count = 4;
                rnic_cm_device* cdev =
                    rnic_cm_create_with_host_memory(&cx5, &ep_c, &hmc);
                if (cdev == nullptr) {
                    throw std::runtime_error("B5 cdev create failed");
                }
                for (std::uint64_t idx = 0; idx < batch_b; ++idx) {
                    rnic_cm_wqe w{};
                    w.wr_id = idx + 1;
                    w.destination = 2;
                    w.payload_bytes = 64;
                    w.sge_count = 1;
                    w.signaled = 1;
                    std::uint64_t wid = 0;
                    const std::uint64_t off = (idx % 4ULL) * psz;
                    if (rnic_cm_post_data_region(
                            cdev, &w, 20, 91, off, 0, &wid)
                        != RNIC_CM_OK) {
                        throw std::runtime_error("B5 cm post failed");
                    }
                }
                rnic_cm_doorbell_batch db{};
                rnic_cm_doorbell(cdev, 0, &db);
                std::map<std::uint64_t, std::vector<std::uint64_t>> wire_due;
                std::uint64_t now_ps = 0;
                std::uint64_t em_pay = 0;
                std::uint64_t em_wire = 0;
                std::size_t ccnt = 0;
                for (int guard = 0; guard < 512 && ccnt < batch_b; ++guard) {
                    while (!wire_due.empty()
                           && wire_due.begin()->first <= now_ps) {
                        const std::uint64_t due = wire_due.begin()->first;
                        for (std::uint64_t tok : wire_due.begin()->second) {
                            rnic_cm_event_info ev{};
                            ev.token = tok;
                            ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                            rnic_cm_event(cdev, &ev, due);
                            ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                            rnic_cm_event(cdev, &ev, due);
                            ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                            rnic_cm_event(cdev, &ev, due);
                        }
                        wire_due.erase(wire_due.begin());
                    }
                    std::uint64_t ch = 0;
                    rnic_cm_progress(cdev, now_ps, &ch);
                    rnic_cm_packet p{};
                    std::size_t cnt = 0;
                    while (rnic_cm_tx_next(cdev, &p, 1, &cnt) == RNIC_CM_OK
                           && cnt == 1) {
                        em_pay += p.payload_bytes;
                        em_wire += p.wire_bytes;
                        wire_due[p.issued_at_ps + 10000ULL].push_back(p.token);
                    }
                    rnic_cm_cqe cqes[16]{};
                    std::size_t got = 0;
                    rnic_cm_poll(cdev, cqes, 16, now_ps, &got);
                    ccnt += got;
                    if (ccnt >= batch_b) {
                        break;
                    }
                    std::uint64_t best =
                        std::numeric_limits<std::uint64_t>::max();
                    std::uint64_t next_ps = 0;
                    if (rnic_cm_next_event_ps(cdev, &next_ps) == RNIC_CM_OK) {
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
                rnic_cm_counter_set cset{};
                rnic_cm_counters(cdev, &cset);
                tracker.record(em_pay, em_wire, cset);

                std::uint64_t rcnt = 0;
                rnic_cm_metadata_accounting_set meta{};
                rnic_cm_memory_access_count(cdev, &rcnt);
                rnic_cm_metadata_accounting(cdev, &meta);
                if (ccnt != batch_b || rcnt != 4ULL * batch_b
                    || meta.mtt_mpt_transactions != 4ULL * batch_b
                    || meta.mtt_mpt_useful_bytes != 88ULL * batch_b
                    || meta.qpc_icm_transactions != batch_b
                    || meta.qpc_icm_useful_bytes != 256ULL * batch_b) {
                    b5_all_exact = false;
                }
                std::uint64_t data_idx = 0;
                std::uint64_t qpc_seen = 0;
                for (std::uint64_t r = 0; r < rcnt; ++r) {
                    rnic_cm_memory_access_record rec{};
                    rnic_cm_memory_access_at(cdev, r, &rec);
                    if (rec.object_kind == RNIC_CM_MEM_OBJ_QPC_ICM) {
                        ++qpc_seen;
                        if (rec.stage_count != 0) {
                            b5_all_exact = false;
                        }
                    } else if (rec.object_kind == RNIC_CM_MEM_OBJ_DATA_REGION) {
                        if (rec.stage_count != 3
                            || rec.stage_0 != RNIC_CM_MEM_STAGE_MKEY
                            || rec.stage_1 != RNIC_CM_MEM_STAGE_MPT
                            || rec.stage_2 != RNIC_CM_MEM_STAGE_MTT
                            || rec.page_index != (data_idx % 4ULL)
                            || rec.mkey != 91) {
                            b5_all_exact = false;
                        }
                        ++data_idx;
                    }
                }
                if (data_idx != batch_b || qpc_seen != batch_b) {
                    b5_all_exact = false;
                }
                rnic_cm_destroy(cdev);

                // DPI-C parity for the same (psz, batch_b) cell.
                rnic_dpi_config dep{};
                dep.version = SIMLLM_RNIC_CM_ABI_VERSION;
                dep.qpn = 7;
                dep.policy_context_token = 1;
                dep.sq_depth = 16;
                dep.cq_depth = 32;
                dep.packetization = 1;
                rnic_dpi_host_memory_config dhm{};
                dhm.version = SIMLLM_RNIC_CM_HOST_MEMORY_VERSION;
                dhm.mkey = 91;
                dhm.data_allocation_id = 20;
                dhm.page_size_bytes = psz;
                dhm.page_count = 4;
                void* ddev = rnic_dpi_create_preset_with_host_memory(
                    "cx5_100g", &dep, &dhm);
                for (std::uint64_t idx = 0; idx < batch_b; ++idx) {
                    rnic_dpi_wqe w{};
                    w.wr_id = idx + 1;
                    w.destination = 2;
                    w.payload_bytes = 64;
                    w.sge_count = 1;
                    w.signaled = 1;
                    std::uint64_t wid = 0;
                    rnic_dpi_post_data_region(
                        ddev, &w, 20, 91, (idx % 4ULL) * psz, 0, &wid);
                }
                rnic_dpi_doorbell_batch ddb{};
                rnic_dpi_doorbell(ddev, 0, &ddb);
                std::map<std::uint64_t, std::vector<std::uint64_t>> dwire_due;
                std::uint64_t dnow = 0;
                std::uint64_t dpay = 0;
                std::uint64_t dwire = 0;
                std::uint64_t dcqes_done = 0;
                for (int guard = 0; guard < 512 && dcqes_done < batch_b;
                     ++guard) {
                    while (!dwire_due.empty()
                           && dwire_due.begin()->first <= dnow) {
                        const std::uint64_t due = dwire_due.begin()->first;
                        for (std::uint64_t tok : dwire_due.begin()->second) {
                            rnic_dpi_event_info ev{};
                            ev.token = tok;
                            ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                            rnic_dpi_event(ddev, &ev, due);
                            ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                            rnic_dpi_event(ddev, &ev, due);
                            ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                            rnic_dpi_event(ddev, &ev, due);
                        }
                        dwire_due.erase(dwire_due.begin());
                    }
                    std::uint64_t ch = 0;
                    rnic_dpi_progress(ddev, dnow, &ch);
                    for (;;) {
                        std::uint32_t has_p = 0;
                        rnic_dpi_packet p{};
                        rnic_dpi_tx_pop_one(ddev, &has_p, &p);
                        if (has_p == 0) {
                            break;
                        }
                        dpay += p.payload_bytes;
                        dwire += p.wire_bytes;
                        dwire_due[p.issued_at_ps + 10000ULL].push_back(p.token);
                    }
                    for (;;) {
                        std::uint32_t has_c = 0;
                        rnic_dpi_cqe cqe{};
                        rnic_dpi_poll_one(ddev, dnow, &has_c, &cqe);
                        if (has_c == 0) {
                            break;
                        }
                        ++dcqes_done;
                    }
                    if (dcqes_done >= batch_b) {
                        break;
                    }
                    std::uint64_t best =
                        std::numeric_limits<std::uint64_t>::max();
                    std::uint64_t next_ps = 0;
                    if (rnic_dpi_next_event_ps(ddev, &next_ps) == RNIC_CM_OK) {
                        best = next_ps;
                    }
                    if (!dwire_due.empty()) {
                        best = std::min(best, dwire_due.begin()->first);
                    }
                    if (best == std::numeric_limits<std::uint64_t>::max()) {
                        break;
                    }
                    dnow = std::max(dnow, best);
                }
                rnic_dpi_counter_set dcset{};
                rnic_dpi_counters(ddev, &dcset);
                tracker.recordDpi(dpay, dwire, dcset);
                std::uint64_t drcnt = 0;
                rnic_dpi_metadata_accounting_set dmeta{};
                rnic_dpi_memory_access_count(ddev, &drcnt);
                rnic_dpi_metadata_accounting(ddev, &dmeta);
                if (drcnt != 4ULL * batch_b
                    || dmeta.mtt_mpt_transactions != 4ULL * batch_b
                    || dmeta.mtt_mpt_useful_bytes != 88ULL * batch_b
                    || dmeta.qpc_icm_transactions != batch_b) {
                    b5_all_exact = false;
                }
                rnic_dpi_destroy(ddev);
            }
        }

        // B6: cx7_400g vs cx5_100g 4x scaling under exact_wire_headers=1 and
        // max_inflight_packets=8 across 64 multi-opcode 8,192 B messages.
        std::vector<WqeSpec> b6_wqes;
        b6_wqes.reserve(64);
        const std::uint8_t b6_ops[3] = {
            RNIC_CM_OPCODE_SEND,
            RNIC_CM_OPCODE_RDMA_WRITE,
            RNIC_CM_OPCODE_RDMA_WRITE_WITH_IMM,
        };
        for (std::size_t i = 0; i < 64; ++i) {
            b6_wqes.push_back(WqeSpec{8192, 1, b6_ops[i % 3], true});
        }
        rnic_cm_config b6_cfg = base_cfg;
        b6_cfg.sq_depth = 64;
        b6_cfg.cq_depth = 128;
        b6_cfg.max_inflight_wqes = 64;
        b6_cfg.max_inflight_packets = 8;
        const StreamRunMetrics b6_cx5 =
            runCmStreamFresh(exact_cx5, b6_cfg, b6_wqes, 100000ULL, tracker);
        const StreamRunMetrics b6_cx7 =
            runCmStreamFresh(exact_cx7, b6_cfg, b6_wqes, 100000ULL, tracker);
        const std::uint64_t b6_wire_diff =
            b6_cx5.wire_bytes >= b6_cx7.wire_bytes
            ? (b6_cx5.wire_bytes - b6_cx7.wire_bytes)
            : (b6_cx7.wire_bytes - b6_cx5.wire_bytes);
        const double b6_cx5_span =
            static_cast<double>(b6_cx5.last_issue_ps - b6_cx5.first_issue_ps);
        const double b6_cx7_span =
            static_cast<double>(b6_cx7.last_issue_ps - b6_cx7.first_issue_ps);
        const double b6_scale_ratio = b6_cx5_span / b6_cx7_span;

        // Refusal controls R1..R8.
        rnic_cm_device* ref_pkt_dev = rnic_cm_create(&cx5, &base_cfg);
        rnic_cm_config v1_cfg = base_cfg;
        v1_cfg.packetization = 0;
        rnic_cm_device* ref_v1_dev = rnic_cm_create(&cx5, &v1_cfg);
        void* ref_dpi_dev = nullptr;
        {
            rnic_dpi_config dcfg{};
            dcfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
            dcfg.qpn = 7;
            dcfg.policy_context_token = 1;
            dcfg.sq_depth = 8;
            dcfg.cq_depth = 16;
            dcfg.packetization = 1;
            ref_dpi_dev = rnic_dpi_create_preset("cx5_100g", &dcfg);
        }

        std::uint64_t dummy_val = 0;
        const bool r1_pass =
            rnic_cm_counter(nullptr, "posted_wqes", &dummy_val)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_cm_counter(ref_pkt_dev, nullptr, &dummy_val)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_cm_counter(ref_pkt_dev, "posted_wqes", nullptr)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_cm_counter(ref_pkt_dev, "no_such_counter", &dummy_val)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_dpi_counter_by_name(nullptr, "posted_wqes", &dummy_val)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_dpi_counter_by_name(ref_dpi_dev, nullptr, &dummy_val)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_dpi_counter_by_name(ref_dpi_dev, "posted_wqes", nullptr)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_dpi_counter_by_name(
                   ref_dpi_dev, "no_such_counter", &dummy_val)
                == RNIC_CM_ERROR_ARGUMENT;

        // R3 & R4 before posting active WQE on ref_pkt_dev.
        rnic_cm_wqe bad_op{};
        bad_op.wr_id = 1;
        bad_op.destination = 2;
        bad_op.payload_bytes = 64;
        bad_op.sge_count = 1;
        bad_op.opcode = 6;
        std::uint64_t bad_wid = 0;
        const int r3_cm = rnic_cm_post(ref_pkt_dev, &bad_op, 0, &bad_wid);
        rnic_dpi_wqe dpi_bad_op{};
        dpi_bad_op.wr_id = 1;
        dpi_bad_op.destination = 2;
        dpi_bad_op.payload_bytes = 64;
        dpi_bad_op.sge_count = 1;
        dpi_bad_op.opcode = 6;
        const int32_t r3_dpi =
            rnic_dpi_post(ref_dpi_dev, &dpi_bad_op, 0, &bad_wid);
        rnic_cm_counter_set after_r3{};
        rnic_cm_counters(ref_pkt_dev, &after_r3);
        const bool r3_pass =
            r3_cm == RNIC_CM_ERROR_ARGUMENT
            && r3_dpi == RNIC_CM_ERROR_ARGUMENT
            && after_r3.posted_wqes == 0;

        rnic_cm_wqe ud_big{};
        ud_big.wr_id = 2;
        ud_big.destination = 2;
        ud_big.payload_bytes = 4097;
        ud_big.sge_count = 1;
        ud_big.opcode = RNIC_CM_OPCODE_UD_SEND;
        const int r4_big = rnic_cm_post(ref_pkt_dev, &ud_big, 0, &bad_wid);
        ud_big.opcode = RNIC_CM_OPCODE_UD_SEND_WITH_IMM;
        const int r4_big_imm = rnic_cm_post(ref_pkt_dev, &ud_big, 0, &bad_wid);
        ud_big.payload_bytes = 512;
        const int r4_nopkt = rnic_cm_post(ref_v1_dev, &ud_big, 0, &bad_wid);
        rnic_cm_counters(ref_pkt_dev, &after_r3);
        const bool r4_pass =
            r4_big == RNIC_CM_ERROR_ARGUMENT
            && r4_big_imm == RNIC_CM_ERROR_ARGUMENT
            && r4_nopkt == RNIC_CM_ERROR_ARGUMENT
            && after_r3.posted_wqes == 0;

        // R2: set_inflight_limits refused without packetization or while active.
        const int r2_nopkt =
            rnic_cm_set_inflight_limits(ref_v1_dev, 2, 8192, 2);
        rnic_cm_wqe ok_wqe{};
        ok_wqe.wr_id = 10;
        ok_wqe.destination = 2;
        ok_wqe.payload_bytes = 64;
        ok_wqe.sge_count = 1;
        rnic_cm_post(ref_pkt_dev, &ok_wqe, 0, &bad_wid);
        const int r2_active_cm =
            rnic_cm_set_inflight_limits(ref_pkt_dev, 2, 8192, 2);
        rnic_dpi_wqe dpi_ok{};
        dpi_ok.wr_id = 10;
        dpi_ok.destination = 2;
        dpi_ok.payload_bytes = 64;
        dpi_ok.sge_count = 1;
        rnic_dpi_post(ref_dpi_dev, &dpi_ok, 0, &bad_wid);
        const int32_t r2_active_dpi =
            rnic_dpi_set_inflight_limits(ref_dpi_dev, 2, 8192, 2);
        const bool r2_pass =
            r2_nopkt == RNIC_CM_ERROR_UNSUPPORTED
            && r2_active_cm == RNIC_CM_ERROR_STATE
            && r2_active_dpi == RNIC_CM_ERROR_STATE;

        rnic_cm_destroy(ref_pkt_dev);
        rnic_cm_destroy(ref_v1_dev);
        rnic_dpi_destroy(ref_dpi_dev);

        // R5: invalid exact_wire_headers flag (> 1) rejected.
        rnic_cm_profile bad_prof = cx5;
        bad_prof.exact_wire_headers = 2;
        char bad_sha[65]{};
        rnic_dpi_profile_params bad_dpi_prof = dpi_exact_cx5;
        bad_dpi_prof.exact_wire_headers = 2;
        rnic_dpi_config ok_dcfg{};
        ok_dcfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
        ok_dcfg.qpn = 7;
        ok_dcfg.policy_context_token = 1;
        ok_dcfg.sq_depth = 8;
        ok_dcfg.cq_depth = 16;
        ok_dcfg.packetization = 1;
        const bool r5_pass =
            rnic_cm_create(&bad_prof, &base_cfg) == nullptr
            && rnic_cm_profile_sha256(&bad_prof, bad_sha, sizeof(bad_sha))
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_dpi_create("bad_exact", "", &bad_dpi_prof, &ok_dcfg)
                == nullptr;

        // R6, R7, R8: host-memory refusals.
        rnic_cm_device* r_hm_dev =
            rnic_cm_create_with_host_memory(&cx5, &hm_ep_cfg, &hm_cfg);
        rnic_cm_memory_access_record dummy_rec{};
        const bool r6_pass =
            r_hm_dev != nullptr
            && rnic_cm_memory_access_count(r_hm_dev, nullptr)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_cm_memory_access_at(r_hm_dev, 0, nullptr)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_cm_memory_access_at(r_hm_dev, 0, &dummy_rec)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_cm_metadata_accounting(r_hm_dev, nullptr)
                == RNIC_CM_ERROR_ARGUMENT;

        rnic_cm_wqe hm_wqe{};
        hm_wqe.wr_id = 1;
        hm_wqe.destination = 2;
        hm_wqe.payload_bytes = 128;
        hm_wqe.sge_count = 1;
        const bool r7_pass =
            r_hm_dev != nullptr
            && rnic_cm_post_data_region(
                   r_hm_dev, &hm_wqe, 16, 999, 0, 0, &bad_wid)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_cm_post_data_region(
                   r_hm_dev, &hm_wqe, 999, 77, 0, 0, &bad_wid)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_cm_post_data_region(
                   r_hm_dev, &hm_wqe, 16, 77, 8192, 0, &bad_wid)
                == RNIC_CM_ERROR_ARGUMENT
            && rnic_cm_post(r_hm_dev, &hm_wqe, 0, &bad_wid)
                == RNIC_CM_ERROR_ARGUMENT;
        rnic_cm_destroy(r_hm_dev);

        rnic_cm_host_memory_config bad_hm_1 = hm_cfg;
        bad_hm_1.page_size_bytes = 3000;
        rnic_cm_host_memory_config bad_hm_2 = hm_cfg;
        bad_hm_2.mkey = 0;
        rnic_cm_host_memory_config bad_hm_3 = hm_cfg;
        bad_hm_3.page_count = 0;
        const bool r8_pass =
            rnic_cm_create_with_host_memory(&cx5, &hm_ep_cfg, nullptr)
                == nullptr
            && rnic_cm_create_with_host_memory(&cx5, &hm_ep_cfg, &bad_hm_1)
                == nullptr
            && rnic_cm_create_with_host_memory(&cx5, &hm_ep_cfg, &bad_hm_2)
                == nullptr
            && rnic_cm_create_with_host_memory(&cx5, &hm_ep_cfg, &bad_hm_3)
                == nullptr;

        const bool g5_pass =
            tracker.cells_checked > 0
            && tracker.total_late_releases == 0
            && tracker.all_byte_conserved;

        std::ofstream out(json_out, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) {
            throw std::runtime_error("cannot open --json-out");
        }
        out << std::fixed << std::setprecision(4);
        out << "{\n";
        out << "  \"guards\": {\n";
        out << "    \"G3_svh_and_c_header_dpi_signature_and_struct_layout_bijection\": "
            << (g3_native ? "true" : "false") << ",\n";
        out << "    \"G4_default_flat_profile_sha256_and_slice_c_d_rows_preserved\": "
            << (g4_pass ? "true" : "false") << ",\n";
        out << "    \"G5_zero_late_releases_and_byte_conservation_across_all_cells\": "
            << (g5_pass ? "true" : "false") << ",\n";
        out << "    \"G6_host_memory_ledger_and_metadata_accounting_read_only_determinism\": "
            << (g6_pass ? "true" : "false") << ",\n";
        out << "    \"cells_checked\": " << tracker.cells_checked << ",\n";
        out << "    \"cx5_100g_sha256\": \"" << cx5_sha << "\",\n";
        out << "    \"cx7_400g_sha256\": \"" << cx7_sha << "\",\n";
        out << "    \"total_late_releases\": " << tracker.total_late_releases << "\n";
        out << "  },\n";

        out << "  \"exact_oracles\": {\n";
        out << "    \"E1_inflight_packet_window_and_named_counter_parity\": {\n";
        out << "      \"all_caps_exact\": " << (e1_all_exact ? "true" : "false") << ",\n";
        out << "      \"packet_caps\": " << jsonU64Vec(e1_caps) << ",\n";
        out << "      \"terminal_inflight_packets\": " << e1_terminal_inflight << ",\n";
        out << "      \"total_named_counters\": " << rnic_cm_counter_count() << ",\n";
        out << "      \"total_packets\": " << e1_total_packets << "\n";
        out << "    },\n";

        out << "    \"E2_exact_rocev2_per_opcode_and_position_header_table\": {\n";
        out << "      \"rc_send_2pkt_headers\": " << jsonU64Vec(e2_rc_send.packet_headers) << ",\n";
        out << "      \"rc_send_2pkt_wire_bytes\": " << e2_rc_send.wire_bytes << ",\n";
        out << "      \"rc_send_imm_2pkt_headers\": " << jsonU64Vec(e2_rc_send_imm.packet_headers) << ",\n";
        out << "      \"rc_send_imm_2pkt_wire_bytes\": " << e2_rc_send_imm.wire_bytes << ",\n";
        out << "      \"rc_write_3pkt_headers\": " << jsonU64Vec(e2_rc_write_3.packet_headers) << ",\n";
        out << "      \"rc_write_3pkt_wire_bytes\": " << e2_rc_write_3.wire_bytes << ",\n";
        out << "      \"rc_write_imm_1pkt_headers\": " << jsonU64Vec(e2_rc_write_imm_1.packet_headers) << ",\n";
        out << "      \"rc_write_imm_1pkt_wire_bytes\": " << e2_rc_write_imm_1.wire_bytes << ",\n";
        out << "      \"rc_write_imm_3pkt_headers\": " << jsonU64Vec(e2_rc_write_imm_3.packet_headers) << ",\n";
        out << "      \"rc_write_imm_3pkt_wire_bytes\": " << e2_rc_write_imm_3.wire_bytes << ",\n";
        out << "      \"ud_send_1pkt_headers\": " << jsonU64Vec(e2_ud_send.packet_headers) << ",\n";
        out << "      \"ud_send_1pkt_wire_bytes\": " << e2_ud_send.wire_bytes << ",\n";
        out << "      \"ud_send_imm_1pkt_headers\": " << jsonU64Vec(e2_ud_send_imm.packet_headers) << ",\n";
        out << "      \"ud_send_imm_1pkt_wire_bytes\": " << e2_ud_send_imm.wire_bytes << "\n";
        out << "    },\n";

        out << "    \"E3_anom02_two_sge_512b_send_segmentation_and_ref5_ref10_zero_gap\": {\n";
        out << "      \"control_1sge_1024b_send_packets\": " << e3_ctrl_1sge_send.packets << ",\n";
        out << "      \"control_1sge_1024b_send_wire_bytes\": " << e3_ctrl_1sge_send.wire_bytes << ",\n";
        out << "      \"control_2sge_1024b_write_packets\": " << e3_ctrl_2sge_write.packets << ",\n";
        out << "      \"control_2sge_1024b_write_wire_bytes\": " << e3_ctrl_2sge_write.wire_bytes << ",\n";
        out << "      \"control_2sge_2048b_send_packets\": " << e3_ctrl_2sge_2048.packets << ",\n";
        out << "      \"control_2sge_2048b_send_wire_bytes\": " << e3_ctrl_2sge_2048.wire_bytes << ",\n";
        out << "      \"ref10_exact_gap_bytes\": " << ref10_gap << ",\n";
        out << "      \"ref10_exact_offsets\": " << jsonU64Vec(e3_ref10_exact.packet_offsets) << ",\n";
        out << "      \"ref10_exact_packets\": " << e3_ref10_exact.packets << ",\n";
        out << "      \"ref10_exact_wire_bytes\": " << e3_ref10_exact.wire_bytes << ",\n";
        out << "      \"ref10_flat_unsegmented_wire_bytes\": " << flat_ref10.wire_bytes << ",\n";
        out << "      \"ref5_exact_gap_bytes\": " << ref5_gap << ",\n";
        out << "      \"ref5_exact_wire_bytes\": " << e3_ref5_exact.wire_bytes << ",\n";
        out << "      \"ref5_flat_wire_bytes\": " << flat_ref5.wire_bytes << "\n";
        out << "    },\n";

        out << "    \"E4_host_memory_access_ledger_stage_sequence_and_mtt_mpt_accounting\": {\n";
        out << "      \"access_record_count\": " << e4_count << ",\n";
        out << "      \"data_region_allocation_id\": " << e4_r2.allocation_id << ",\n";
        out << "      \"data_region_mkey\": " << e4_r2.mkey << ",\n";
        out << "      \"data_region_page_index\": " << e4_r2.page_index << ",\n";
        out << "      \"data_region_stages\": " << jsonStrVec(e4_stages) << ",\n";
        out << "      \"data_region_translation_tx_count\": " << e4_r2.translation_tx_count << ",\n";
        out << "      \"mtt_mpt_transactions\": " << e4_meta.mtt_mpt_transactions << ",\n";
        out << "      \"mtt_mpt_useful_bytes\": " << e4_meta.mtt_mpt_useful_bytes << ",\n";
        out << "      \"order_and_dpi_parity_exact\": " << (e4_order_exact ? "true" : "false") << ",\n";
        out << "      \"qpc_icm_transactions\": " << e4_meta.qpc_icm_transactions << ",\n";
        out << "      \"qpc_icm_useful_bytes\": " << e4_meta.qpc_icm_useful_bytes << "\n";
        out << "    },\n";

        out << "    \"E5_dpi_trace_replay_roundtrip_with_69_counters_and_exact_headers\": {\n";
        out << "      \"first_diff_line\": " << e5_file_rep.first_diff_line << ",\n";
        out << "      \"lines_replayed\": " << e5_file_rep.lines_replayed << ",\n";
        out << "      \"per_transaction_counter_mismatches\": " << e5_step_mismatches << ",\n";
        out << "      \"replay_status\": " << e5_file_rc << ",\n";
        out << "      \"total_counters_verified\": " << SIMLLM_RNIC_DPI_TOTAL_COUNTER_COUNT << "\n";
        out << "    }\n";
        out << "  },\n";

        out << "  \"behavioral_instances\": {\n";
        out << "    \"B1_inflight_window_axis_sweep_wqes_bytes_packets\": {\n";
        out << "      \"bounds_held\": " << (b1_bounds_held ? "true" : "false") << ",\n";
        out << "      \"byte_caps\": " << jsonU64Vec(b1_byte_caps) << ",\n";
        out << "      \"byte_goodput_gbps\": " << jsonDoubleVec(b1_byte_goodput_gbps) << ",\n";
        out << "      \"byte_peak_inflight_packets\": " << jsonU64Vec(b1_byte_peaks) << ",\n";
        out << "      \"packet_caps\": " << jsonU64Vec(b1_pkt_caps) << ",\n";
        out << "      \"packet_goodput_gbps\": " << jsonDoubleVec(b1_pkt_goodput_gbps) << ",\n";
        out << "      \"packet_peak_inflight_packets\": " << jsonU64Vec(b1_pkt_peaks) << ",\n";
        out << "      \"strictly_increasing_goodput\": " << (b1_strict ? "true" : "false") << ",\n";
        out << "      \"wqe_caps\": " << jsonU64Vec(b1_wqe_caps) << ",\n";
        out << "      \"wqe_goodput_gbps\": " << jsonDoubleVec(b1_wqe_goodput_gbps) << ",\n";
        out << "      \"wqe_peak_inflight_packets\": " << jsonU64Vec(b1_wqe_peaks) << "\n";
        out << "    },\n";

        out << "    \"B2_dynamic_per_scenario_set_inflight_limits_parity\": {\n";
        out << "      \"cm_peak_inflight_packets\": " << jsonU64Vec(b2_cm_peaks) << ",\n";
        out << "      \"dpi_peak_inflight_packets\": " << jsonU64Vec(b2_dpi_peaks) << ",\n";
        out << "      \"fresh_endpoint_span_residual_ps\": " << b2_max_span_residual_ps << "\n";
        out << "    },\n";

        out << "    \"B3_mtu_and_opcode_exact_vs_flat_wire_overhead_sweep\": {\n";
        out << "      \"mtus\": " << jsonU64Vec(b3_mtus) << ",\n";
        out << "      \"rdma_write_delta_vs_flat_bytes\": " << jsonI64Vec(b3_write_deltas) << ",\n";
        out << "      \"rdma_write_exact_wire_bytes\": " << jsonU64Vec(b3_write_exact_wires) << ",\n";
        out << "      \"rdma_write_imm_delta_vs_flat_bytes\": " << jsonI64Vec(b3_write_imm_deltas) << ",\n";
        out << "      \"rdma_write_imm_exact_wire_bytes\": " << jsonU64Vec(b3_write_imm_exact_wires) << ",\n";
        out << "      \"send_delta_vs_flat_bytes\": " << jsonI64Vec(b3_send_deltas) << ",\n";
        out << "      \"send_exact_wire_bytes\": " << jsonU64Vec(b3_send_exact_wires) << ",\n";
        out << "      \"wire_bytes_rise_as_mtu_decreases\": "
            << (b3_wire_rises_as_mtu_decreases ? "true" : "false") << "\n";
        out << "    },\n";

        out << "    \"B4_anom02_two_sge_512b_goodput_and_packet_rate_shift\": {\n";
        out << "      \"control_1sge_send_packets\": " << b4_1sge_send.packets << ",\n";
        out << "      \"control_1sge_send_span_ps\": "
            << (b4_1sge_send.last_issue_ps - b4_1sge_send.first_issue_ps) << ",\n";
        out << "      \"control_1sge_send_wire_bytes\": " << b4_1sge_send.wire_bytes << ",\n";
        out << "      \"control_2sge_write_packets\": " << b4_2sge_write.packets << ",\n";
        out << "      \"control_2sge_write_wire_bytes\": " << b4_2sge_write.wire_bytes << ",\n";
        out << "      \"two_sge_send_packets\": " << b4_2sge_send.packets << ",\n";
        out << "      \"two_sge_send_span_ps\": "
            << (b4_2sge_send.last_issue_ps - b4_2sge_send.first_issue_ps) << ",\n";
        out << "      \"two_sge_send_wire_bytes\": " << b4_2sge_send.wire_bytes << "\n";
        out << "    },\n";

        out << "    \"B5_host_memory_batch_and_page_size_scaling_via_facade_and_dpi\": {\n";
        out << "      \"all_cells_exact\": " << (b5_all_exact ? "true" : "false") << ",\n";
        out << "      \"batch_sizes\": " << jsonU64Vec(b5_batches) << ",\n";
        out << "      \"mtt_mpt_transactions_per_wqe\": 4,\n";
        out << "      \"mtt_mpt_useful_bytes_per_wqe\": 88,\n";
        out << "      \"page_sizes\": " << jsonU64Vec(b5_pages) << ",\n";
        out << "      \"qpc_icm_transactions_per_wqe\": 1,\n";
        out << "      \"qpc_translation_stages\": 0\n";
        out << "    },\n";

        out << "    \"B6_cx5_vs_cx7_exact_header_and_packet_window_4x_scaling\": {\n";
        out << "      \"cx5_packets\": " << b6_cx5.packets << ",\n";
        out << "      \"cx5_span_ps\": " << (b6_cx5.last_issue_ps - b6_cx5.first_issue_ps) << ",\n";
        out << "      \"cx5_wire_bytes\": " << b6_cx5.wire_bytes << ",\n";
        out << "      \"cx7_packets\": " << b6_cx7.packets << ",\n";
        out << "      \"cx7_span_ps\": " << (b6_cx7.last_issue_ps - b6_cx7.first_issue_ps) << ",\n";
        out << "      \"cx7_wire_bytes\": " << b6_cx7.wire_bytes << ",\n";
        out << "      \"scale_ratio\": " << b6_scale_ratio << ",\n";
        out << "      \"wire_byte_difference\": " << b6_wire_diff << "\n";
        out << "    }\n";
        out << "  },\n";

        out << "  \"refusal_controls\": {\n";
        out << "    \"R1_unknown_or_null_named_counter_rejected_on_c_and_dpi\": "
            << (r1_pass ? "true" : "false") << ",\n";
        out << "    \"R2_set_inflight_limits_refused_without_packetization_or_while_active\": "
            << (r2_pass ? "true" : "false") << ",\n";
        out << "    \"R3_invalid_wqe_opcode_rejected_without_mutating_counters\": "
            << (r3_pass ? "true" : "false") << ",\n";
        out << "    \"R4_ud_send_above_operating_mtu_rejected_fail_closed\": "
            << (r4_pass ? "true" : "false") << ",\n";
        out << "    \"R5_invalid_exact_wire_headers_flag_rejected\": "
            << (r5_pass ? "true" : "false") << ",\n";
        out << "    \"R6_host_memory_out_of_range_or_null_ledger_query_rejected\": "
            << (r6_pass ? "true" : "false") << ",\n";
        out << "    \"R7_host_memory_invalid_mkey_or_out_of_bounds_offset_rejected\": "
            << (r7_pass ? "true" : "false") << ",\n";
        out << "    \"R8_host_memory_bad_geometry_rejected_at_create\": "
            << (r8_pass ? "true" : "false") << "\n";
        out << "  }\n";
        out << "}\n";
        out.flush();
        return out.good() ? 0 : 1;
    } catch (const std::exception& err) {
        std::cerr << "cmodel_facade_extensions_probe error: " << err.what()
                  << '\n';
        return 1;
    }
}
