#include "simllm/rnic/rdma_work_queue.h"

#include "fake_network.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace simllm::rnic;
using simllm::rnic::testing::FakeNetworkPort;

class AbiV2PacketPort final : public NetworkPort {
public:
    AbiV2PacketPort(Picoseconds issue_delay_ps, Picoseconds wire_rtt_ps)
        : issue_delay_ps_(issue_delay_ps), wire_rtt_ps_(wire_rtt_ps) {}

    NetworkPortCapabilities capabilities() const noexcept override {
        NetworkPortCapabilities caps;
        caps.abi_version = kNetworkPortAbiVersionV2;
        caps.packet_attempt_events = true;
        return caps;
    }

    NetworkSubmitResult trySubmit(
        const NetworkTxDescriptor& descriptor,
        Picoseconds now_ps) override {
        const NetworkToken ext_tok = next_token_++;
        const NetworkToken pkt_tok = next_token_++;
        const Picoseconds tx_start = now_ps + issue_delay_ps_;
        const Picoseconds done = now_ps + wire_rtt_ps_;

        NetworkEvent ev_start;
        ev_start.abi_version = kNetworkPortAbiVersionV2;
        ev_start.scope = NetworkEventScope::PacketAttempt;
        ev_start.kind = NetworkEventKind::PacketTxStarted;
        ev_start.token = pkt_tok;
        ev_start.parent_token = ext_tok;
        ev_start.wqe_id = descriptor.wqe_id;
        ev_start.event_time_ps = tx_start;
        ev_start.packet_kind = NetworkPacketKind::Data;
        ev_start.payload_bytes = descriptor.payload_bytes;
        ev_start.wire_bytes = descriptor.payload_bytes + 64;
        events_.emplace_back(tx_start, ev_start);

        NetworkEvent ev_pkt_done = ev_start;
        ev_pkt_done.kind = NetworkEventKind::Delivered;
        ev_pkt_done.event_time_ps = done;
        events_.emplace_back(done, ev_pkt_done);

        NetworkEvent ev_ext;
        ev_ext.abi_version = kNetworkPortAbiVersionV2;
        ev_ext.scope = NetworkEventScope::FlowExtent;
        ev_ext.kind = NetworkEventKind::Delivered;
        ev_ext.token = ext_tok;
        ev_ext.wqe_id = descriptor.wqe_id;
        ev_ext.event_time_ps = done;
        events_.emplace_back(done, ev_ext);
        return NetworkSubmitResult::accepted(ext_tok);
    }

    std::optional<Picoseconds> nextEventTime() const {
        if (events_.empty()) {
            return std::nullopt;
        }
        Picoseconds best = events_.front().first;
        for (const auto& item : events_) {
            best = std::min(best, item.first);
        }
        return best;
    }

    std::vector<NetworkEvent> takeDue(Picoseconds now_ps) {
        std::vector<NetworkEvent> due;
        std::vector<std::pair<Picoseconds, NetworkEvent>> rem;
        for (const auto& item : events_) {
            if (item.first <= now_ps) {
                due.push_back(item.second);
            } else {
                rem.push_back(item);
            }
        }
        events_ = std::move(rem);
        return due;
    }

private:
    Picoseconds issue_delay_ps_{0};
    Picoseconds wire_rtt_ps_{0};
    NetworkToken next_token_{1};
    std::vector<std::pair<Picoseconds, NetworkEvent>> events_;
};

void writeText(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("cannot open output path: " + path.string());
    }
    out << content << '\n';
    if (!out) {
        throw std::runtime_error("failed writing output path: " + path.string());
    }
}

void pumpPorts(
    RdmaWorkQueueSession& sess,
    const std::vector<std::tuple<std::uint32_t, std::uint64_t, FakeNetworkPort*>>&
        ports,
    Picoseconds start_ps = 0) {
    Picoseconds now = start_ps;
    for (int guard = 0; guard < 20000; ++guard) {
        std::optional<Picoseconds> next = sess.nextEventTime();
        for (const auto& [ep, sq_id, port] : ports) {
            static_cast<void>(ep);
            static_cast<void>(sq_id);
            const auto pn = port->nextCompletionTime();
            if (pn.has_value() && (!next.has_value() || *pn < *next)) {
                next = pn;
            }
        }
        if (!next.has_value()) {
            break;
        }
        now = std::max(now, *next);
        for (const auto& [ep, sq_id, port] : ports) {
            for (const auto& ev : port->takeDue(now)) {
                sess.onNetworkEvent(ep, sq_id, ev);
            }
        }
        sess.progress(now);
    }
}

template <typename Fn>
bool expectThrows(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

RdmaCqConfig makeCq(
    std::uint32_t endpoint,
    std::uint64_t cq_id,
    std::size_t cq_depth) {
    RdmaCqConfig cfg;
    cfg.endpoint = endpoint;
    cfg.cq_id = cq_id;
    cfg.cq_depth = cq_depth;
    return cfg;
}

std::string probeHardwareSha256(const std::string& cell_name) {
    // Deterministic 64-hex FNV-derived structural fixture digest per probe cell.
    std::uint64_t h0 = 14695981039346656037ULL;
    std::uint64_t h1 = 1099511628211ULL ^ 0x9E3779B97F4A7C15ULL;
    std::uint64_t h2 = 0xD6E8FEB86659FD93ULL;
    std::uint64_t h3 = 0xA5A5A5A55A5A5A5AULL;
    for (unsigned char ch : cell_name) {
        h0 = (h0 ^ ch) * 1099511628211ULL;
        h1 = (h1 ^ (static_cast<std::uint64_t>(ch) << 1U)) * 0x9E3779B97F4A7C15ULL;
        h2 = (h2 + ch + 0x517CC1B727220A95ULL) ^ (h0 >> 17U);
        h3 = (h3 ^ h2) * 0x94D049BB133111EBULL;
    }
    const auto hex16 = [](std::uint64_t v) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s(16, '0');
        for (int i = 15; i >= 0; --i) {
            s[static_cast<std::size_t>(i)] = kHex[v & 0xFU];
            v >>= 4U;
        }
        return s;
    };
    return hex16(h0) + hex16(h1) + hex16(h2) + hex16(h3);
}

int runProbe(
    const std::filesystem::path& json_out,
    const std::filesystem::path& bk_dir) {
    bool g4_ok = true;
    bool g5_ok = true;
    std::vector<std::string> bk_files;

    auto recordQuiescent = [&](const std::string& name,
                               RdmaWorkQueueSession& sess) {
        sess.validateInvariants();
        if (!sess.quiescent()) {
            g5_ok = false;
        }
        for (const RdmaWqeRecord& rec : sess.wqeRecords()) {
            if (rec.timeline.first_packet_at_ps.has_value()) {
                const Picoseconds base =
                    rec.timeline.ibverbs_entry_at_ps.value_or(
                        rec.timeline.posted_at_ps);
                if (rec.timeline.derivedStartLatencyPs()
                    != std::optional<Picoseconds>(
                        *rec.timeline.first_packet_at_ps - base)) {
                    g4_ok = false;
                }
            } else if (rec.timeline.derivedStartLatencyPs().has_value()) {
                g4_ok = false;
            }
        }
        const std::filesystem::path p = bk_dir / (name + ".json");
        writeText(
            p,
            sess.renderBookkeepingV2Json(
                "back9-" + name, probeHardwareSha256(name)));
        bk_files.push_back(p.filename().string());
    };

    // --- E1: WQEBB & inline encoding ---
    struct E1Case {
        std::string name;
        RdmaSendWr wr;
    };
    std::vector<E1Case> e1_cases;
    {
        RdmaSendWr w;
        w.opcode = RdmaWqeOpcode::Send;
        w.payload_bytes = 0;
        w.sge_count = 0;
        e1_cases.push_back({"send_zero_0b", w});
    }
    {
        RdmaSendWr w;
        w.opcode = RdmaWqeOpcode::Send;
        w.payload_bytes = 256;
        w.sge_count = 2;
        e1_cases.push_back({"send_sge_256b_2sge", w});
    }
    {
        RdmaSendWr w;
        w.opcode = RdmaWqeOpcode::Send;
        w.payload_bytes = 32;
        w.inline_data = true;
        e1_cases.push_back({"send_inline_32b", w});
    }
    {
        RdmaSendWr w;
        w.opcode = RdmaWqeOpcode::SendWithImm;
        w.imm_data = 0xCAFE1234U;
        w.payload_bytes = 128;
        w.inline_data = true;
        e1_cases.push_back({"send_inline_128b", w});
    }
    {
        RdmaSendWr w;
        w.opcode = RdmaWqeOpcode::RdmaRead;
        w.payload_bytes = 8192;
        w.sge_count = 4;
        e1_cases.push_back({"rdma_read_8192b_4sge", w});
    }
    {
        RdmaSendWr w;
        w.opcode = RdmaWqeOpcode::AtomicCmpAndSwp;
        w.payload_bytes = 8;
        w.sge_count = 1;
        e1_cases.push_back({"atomic_cas_8b", w});
    }

    std::ostringstream e1_json;
    e1_json << '{';
    for (std::size_t idx = 0; idx < e1_cases.size(); ++idx) {
        FakeNetworkPort port(16, 100);
        RdmaWorkQueueSession sess;
        RdmaCqConfig cq = makeCq(0, 1, 8);
        RdmaCqConfig rcq = makeCq(1, 2, 8);
        sess.registerCq(cq);
        sess.registerCq(rcq);
        RdmaRqConfig rq{1, 1, 200, 2, 8, 4};
        sess.registerRq(rq);
        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.qpn = 100;
        sq.send_cq_id = 1;
        sq.doorbell_service_ps = 500;
        sq.wqe_fetch_per_wqebb_ps = 100;
        sq.qpc_lookup_service_ps = 40;
        sq.payload_dma_per_64b_ps = 50;
        sq.scheduler_service_ps = 20;
        sq.network_port = &port;
        sess.registerSq(sq);

        RdmaSendWr wr = e1_cases[idx].wr;
        wr.wr_id = idx + 1;
        wr.destination_endpoint = 1;
        wr.destination_qpn = 200;
        if (consumesResponderRecv(wr.opcode)) {
            RdmaRecvWr rwr;
            rwr.wr_id = 500 + idx;
            rwr.buffer_bytes = 4096;
            sess.postRecv(1, 1, rwr, 0);
        }
        const auto p = sess.postSend(0, 1, wr, 0);
        if (p.status != RdmaPostStatus::Accepted) {
            throw std::runtime_error("E1 postSend failed");
        }
        sess.ringDoorbell(0, 1, 0);
        pumpPorts(sess, {{0, 1, &port}});
        sess.pollCq(0, 1, 8, 2000);
        sess.pollCq(1, 2, 8, 2000);
        const RdmaWqeRecord& rec = sess.wqeByKey(p.key);
        if (rec.timeline.ibverbs_entry_at_ps.has_value()) {
            g4_ok = false;
        }
        const Picoseconds fetch_ps = *rec.timeline.wqe_fetch_end_at_ps
            - *rec.timeline.wqe_fetch_begin_at_ps;
        const Picoseconds dma_ps = *rec.timeline.payload_ready_at_ps
            - *rec.timeline.qpc_ready_at_ps;
        if (idx > 0) {
            e1_json << ',';
        }
        e1_json << '"' << e1_cases[idx].name << "\":{"
                << "\"admitted_at_ps\":" << *rec.timeline.admitted_at_ps << ','
                << "\"payload_dma_ps\":" << dma_ps << ','
                << "\"total_wqe_bytes\":" << rec.encoding.total_wqe_bytes << ','
                << "\"wqe_fetch_ps\":" << fetch_ps << ','
                << "\"wqebb_count\":" << rec.encoding.wqebb_count << '}';
        recordQuiescent("e1_" + e1_cases[idx].name, sess);
    }
    e1_json << '}';

    // --- E2: Two WQs sharing standalone CQ + RQ match + one-sided no-RQ ---
    std::ostringstream e2_cq10, e2_cq20;
    std::size_t e2_matches = 0;
    {
        FakeNetworkPort p1(16, 1000), p2(16, 1000), p3(16, 1000);
        RdmaWorkQueueSession sess;
        RdmaCqConfig cq10 = makeCq(0, 10, 4);
        cq10.cqe_write_service_ps = 50;
        RdmaCqConfig cq20 = makeCq(1, 20, 4);
        cq20.cqe_write_service_ps = 50;
        sess.registerCq(cq10);
        sess.registerCq(cq20);

        RdmaSqConfig sq1;
        sq1.endpoint = 0;
        sq1.sq_id = 1;
        sq1.qpn = 101;
        sq1.send_cq_id = 10;
        sq1.doorbell_service_ps = 200;
        sq1.wqe_fetch_per_wqebb_ps = 100;
        sq1.qpc_lookup_service_ps = 50;
        sq1.scheduler_service_ps = 50;
        sq1.network_port = &p1;
        sess.registerSq(sq1);

        RdmaSqConfig sq2 = sq1;
        sq2.sq_id = 2;
        sq2.qpn = 102;
        sq2.network_port = &p2;
        sess.registerSq(sq2);

        RdmaRqConfig rq1{1, 1, 201, 20, 4, 4};
        sess.registerRq(rq1);

        RdmaSqConfig sq3 = sq1;
        sq3.endpoint = 1;
        sq3.sq_id = 3;
        sq3.qpn = 201;
        sq3.send_cq_id = 20;
        sq3.network_port = &p3;
        sess.registerSq(sq3);

        RdmaRecvWr r1;
        r1.wr_id = 9001;
        r1.buffer_bytes = 4096;
        RdmaRecvWr r2 = r1;
        r2.wr_id = 9002;
        sess.postRecv(1, 1, r1, 0);
        sess.postRecv(1, 1, r2, 0);

        RdmaSendWr s1;
        s1.wr_id = 1001;
        s1.destination_endpoint = 1;
        s1.destination_qpn = 201;
        s1.payload_bytes = 1024;
        s1.opcode = RdmaWqeOpcode::SendWithImm;
        s1.imm_data = 0xABCD0001U;
        sess.postSend(0, 1, s1, 0);
        sess.ringDoorbell(0, 1, 0);

        RdmaSendWr s3;
        s3.wr_id = 3001;
        s3.destination_endpoint = 0;
        s3.destination_qpn = 101;
        s3.payload_bytes = 512;
        s3.opcode = RdmaWqeOpcode::RdmaWrite;
        sess.postSend(1, 3, s3, 50);
        sess.ringDoorbell(1, 3, 50);

        RdmaSendWr s2;
        s2.wr_id = 2001;
        s2.destination_endpoint = 1;
        s2.destination_qpn = 201;
        s2.payload_bytes = 2048;
        s2.opcode = RdmaWqeOpcode::Send;
        sess.postSend(0, 2, s2, 100);
        sess.ringDoorbell(0, 2, 100);

        pumpPorts(sess, {{0, 1, &p1}, {0, 2, &p2}, {1, 3, &p3}});
        const auto c10 = sess.pollCq(0, 10, 8, 1600);
        const auto c20 = sess.pollCq(1, 20, 8, 1600);
        e2_matches = sess.rxMatches().size();

        e2_cq10 << '[';
        for (std::size_t i = 0; i < c10.size(); ++i) {
            if (i > 0) {
                e2_cq10 << ',';
            }
            const bool vbc = (c10[i].valid_fields & kRdmaCqeValidByteCount) != 0;
            e2_cq10 << "{\"byte_count\":" << c10[i].byte_count
                    << ",\"cq_producer_index\":" << c10[i].cq_producer_index
                    << ",\"cqe_sequence\":" << c10[i].cqe_sequence
                    << ",\"is_responder\":" << (c10[i].is_responder ? "true" : "false")
                    << ",\"qpn\":" << c10[i].qpn
                    << ",\"valid_byte_count\":" << (vbc ? "true" : "false")
                    << ",\"visible_at_ps\":" << c10[i].visible_at_ps
                    << ",\"wr_id\":" << c10[i].wr_id << '}';
        }
        e2_cq10 << ']';

        e2_cq20 << '[';
        for (std::size_t i = 0; i < c20.size(); ++i) {
            if (i > 0) {
                e2_cq20 << ',';
            }
            const bool vbc = (c20[i].valid_fields & kRdmaCqeValidByteCount) != 0;
            const bool vim = (c20[i].valid_fields & kRdmaCqeValidImmData) != 0;
            e2_cq20 << "{\"byte_count\":" << c20[i].byte_count
                    << ",\"cq_producer_index\":" << c20[i].cq_producer_index
                    << ",\"cqe_sequence\":" << c20[i].cqe_sequence;
            if (c20[i].is_responder) {
                e2_cq20 << ",\"imm_data\":" << c20[i].imm_data;
            }
            e2_cq20 << ",\"is_responder\":" << (c20[i].is_responder ? "true" : "false")
                    << ",\"qpn\":" << c20[i].qpn
                    << ",\"source_qpn\":" << c20[i].source_qpn
                    << ",\"valid_byte_count\":" << (vbc ? "true" : "false")
                    << ",\"valid_imm_data\":" << (vim ? "true" : "false")
                    << ",\"visible_at_ps\":" << c20[i].visible_at_ps
                    << ",\"wr_id\":" << c20[i].wr_id << '}';
        }
        e2_cq20 << ']';
        recordQuiescent("e2_shared_cq_rq_match", sess);
    }

    // --- E3: SRQ dynamic QP matching, LWM, and RNR ---
    std::vector<std::uint32_t> e3_qpns;
    std::size_t e3_lwm_cnt = 0;
    Picoseconds e3_lwm_ps = 0;
    std::string e3_rnr_status;
    unsigned int e3_rnr_syn = 0;
    bool e3_rnr_cqe_on_unsig = false;
    {
        FakeNetworkPort p1(16, 800), p2(16, 800);
        RdmaWorkQueueSession sess;
        sess.registerCq(makeCq(0, 10, 8));
        sess.registerCq(makeCq(1, 30, 8));
        RdmaSrqConfig srq{1, 1, 30, 4, 4, 1};
        sess.registerSrq(srq);
        sess.attachResponderQpToSrq(1, 301, 1);
        sess.attachResponderQpToSrq(1, 302, 1);

        RdmaSqConfig sq1;
        sq1.endpoint = 0;
        sq1.sq_id = 1;
        sq1.qpn = 111;
        sq1.send_cq_id = 10;
        sq1.doorbell_service_ps = 100;
        sq1.wqe_fetch_per_wqebb_ps = 50;
        sq1.qpc_lookup_enabled = false;
        sq1.scheduler_service_ps = 50;
        sq1.network_port = &p1;
        sess.registerSq(sq1);

        RdmaSqConfig sq2 = sq1;
        sq2.sq_id = 2;
        sq2.qpn = 112;
        sq2.network_port = &p2;
        sess.registerSq(sq2);

        for (std::uint64_t i = 1; i <= 3; ++i) {
            RdmaRecvWr r;
            r.wr_id = 700 + i;
            r.buffer_bytes = 4096;
            sess.postSrqRecv(1, 1, r, 0);
        }

        auto sendAt = [&](std::uint64_t sq_id,
                          std::uint32_t dqpn,
                          std::uint64_t bytes,
                          Picoseconds t,
                          bool sig) {
            RdmaSendWr s;
            s.wr_id = 800 + t;
            s.destination_endpoint = 1;
            s.destination_qpn = dqpn;
            s.payload_bytes = bytes;
            s.signaled = sig;
            sess.postSend(0, sq_id, s, t);
            sess.ringDoorbell(0, sq_id, t);
        };
        sendAt(1, 302, 512, 0, true);     // retires at 1000
        sendAt(2, 301, 768, 200, true);   // retires at 1200 -> remaining 1 <= lwm 1
        sendAt(1, 302, 256, 400, true);   // retires at 1400 -> remaining 0
        pumpPorts(sess, {{0, 1, &p1}, {0, 2, &p2}});
        sess.pollCq(0, 10, 8, 1500);
        sess.pollCq(1, 30, 8, 1500);
        for (const auto& m : sess.rxMatches()) {
            e3_qpns.push_back(m.matched_qpn);
        }
        e3_lwm_cnt = sess.srqLimitEvents().size();
        if (!sess.srqLimitEvents().empty()) {
            e3_lwm_ps = sess.srqLimitEvents()[0].observed_at_ps;
        }
        // Save clean SRQ 3-match quiescent bookkeeping before RNR test.
        recordQuiescent("e3_srq_dynamic_match", sess);

        // Fourth send (unsignaled!) against empty SRQ -> RNR error CQE!
        sendAt(2, 301, 256, 1600, false);
        pumpPorts(sess, {{0, 1, &p1}, {0, 2, &p2}}, 1600);
        const auto err_cqes = sess.pollCq(0, 10, 8, 3000);
        if (err_cqes.size() == 1) {
            e3_rnr_cqe_on_unsig = true;
            e3_rnr_status = toString(err_cqes[0].status);
            e3_rnr_syn = err_cqes[0].syndrome;
        }
    }

    // --- E4: Fence serialization and start latency (ABI v2 packet port) ---
    Picoseconds e4_w1_adm = 0, e4_w1_fp = 0, e4_w1_ret = 0, e4_w1_dsl = 0;
    Picoseconds e4_w1_ibv = 0;
    Picoseconds e4_w2_fe = 0, e4_w2_adm = 0, e4_w2_fp = 0, e4_w2_ret = 0,
                e4_w2_dsl = 0;
    bool e4_w2_ibv_null = false;
    {
        AbiV2PacketPort v2port(25, 2000);
        RdmaWorkQueueSession sess;
        sess.registerCq(makeCq(0, 1, 8));
        sess.registerCq(makeCq(1, 2, 8));
        sess.registerRq(RdmaRqConfig{1, 1, 200, 2, 4, 4});
        RdmaRecvWr rwr;
        rwr.wr_id = 55;
        rwr.buffer_bytes = 4096;
        sess.postRecv(1, 1, rwr, 0);

        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.qpn = 100;
        sq.send_cq_id = 1;
        sq.doorbell_service_ps = 100;
        sq.wqe_fetch_per_wqebb_ps = 50;
        sq.qpc_lookup_enabled = false;
        sq.scheduler_service_ps = 25;
        sq.network_port = &v2port;
        sess.registerSq(sq);

        RdmaSendWr w1;
        w1.wr_id = 1;
        w1.opcode = RdmaWqeOpcode::RdmaRead;
        w1.payload_bytes = 4096;
        w1.sge_count = 1;
        w1.signaled = false;
        w1.destination_endpoint = 1;
        w1.destination_qpn = 200;
        w1.ibverbs_entry_at_ps = 80;

        RdmaSendWr w2;
        w2.wr_id = 2;
        w2.opcode = RdmaWqeOpcode::Send;
        w2.payload_bytes = 64;
        w2.inline_data = true;
        w2.fence = true;
        w2.signaled = true;
        w2.destination_endpoint = 1;
        w2.destination_qpn = 200;

        const auto p1 = sess.postSend(0, 1, w1, 100);
        const auto p2 = sess.postSend(0, 1, w2, 100);
        sess.ringDoorbell(0, 1, 100);

        Picoseconds now = 100;
        for (int guard = 0; guard < 1000; ++guard) {
            std::optional<Picoseconds> nxt = sess.nextEventTime();
            const auto pn = v2port.nextEventTime();
            if (pn.has_value() && (!nxt.has_value() || *pn < *nxt)) {
                nxt = pn;
            }
            if (!nxt.has_value()) {
                break;
            }
            now = std::max(now, *nxt);
            for (const auto& ev : v2port.takeDue(now)) {
                sess.onNetworkEvent(0, 1, ev);
            }
            sess.progress(now);
        }
        sess.pollCq(0, 1, 8, 4500);
        sess.pollCq(1, 2, 8, 4500);

        const RdmaWqeRecord& r1 = sess.wqeByKey(p1.key);
        const RdmaWqeRecord& r2 = sess.wqeByKey(p2.key);
        e4_w1_ibv = *r1.timeline.ibverbs_entry_at_ps;
        e4_w1_adm = *r1.timeline.admitted_at_ps;
        e4_w1_fp = *r1.timeline.first_packet_at_ps;
        e4_w1_ret = *r1.timeline.transport_retired_at_ps;
        e4_w1_dsl = *r1.timeline.derivedStartLatencyPs();
        e4_w2_ibv_null = !r2.timeline.ibverbs_entry_at_ps.has_value();
        e4_w2_fe = *r2.timeline.wqe_fetch_end_at_ps;
        e4_w2_adm = *r2.timeline.admitted_at_ps;
        e4_w2_fp = *r2.timeline.first_packet_at_ps;
        e4_w2_ret = *r2.timeline.transport_retired_at_ps;
        e4_w2_dsl = *r2.timeline.derivedStartLatencyPs();
        recordQuiescent("e4_fence_and_start_latency", sess);
    }

    // --- E5: Unsignaled reclaim 3 paths and WQEBB circular wrap ---
    std::size_t e5_occ_before_poll = 0;
    std::string e5_pre_poll_status;
    std::vector<std::string> e5_r1_reasons, e5_r2_reasons;
    std::vector<std::size_t> e5_w3_slots, e5_w4_slots;
    Picoseconds e5_drain_ps = 0, e5_td_ps = 0;
    std::string e5_td_reason;
    {
        FakeNetworkPort p1(16, 200), p2(16, 200);
        RdmaWorkQueueSession sess;
        sess.registerCq(makeCq(0, 1, 8));
        RdmaSqConfig sq1;
        sq1.endpoint = 0;
        sq1.sq_id = 1;
        sq1.qpn = 10;
        sq1.send_cq_id = 1;
        sq1.sq_wr_depth = 4;
        sq1.sq_wqebb_capacity = 6;
        sq1.doorbell_service_ps = 50;
        sq1.wqe_fetch_per_wqebb_ps = 10;
        sq1.qpc_lookup_enabled = false;
        sq1.scheduler_service_ps = 10;
        sq1.network_port = &p1;
        sess.registerSq(sq1);

        RdmaSqConfig sq2 = sq1;
        sq2.sq_id = 2;
        sq2.qpn = 11;
        sq2.network_port = &p2;
        sess.registerSq(sq2);

        RdmaSendWr w_inl3;
        w_inl3.opcode = RdmaWqeOpcode::RdmaWrite;
        w_inl3.payload_bytes = 128;
        w_inl3.inline_data = true;
        w_inl3.signaled = false;

        RdmaSendWr w_sge1;
        w_sge1.opcode = RdmaWqeOpcode::RdmaWrite;
        w_sge1.payload_bytes = 64;
        w_sge1.sge_count = 1;
        w_sge1.inline_data = false;
        w_sge1.signaled = true;

        const auto k1 = sess.postSend(0, 1, w_inl3, 0);
        const auto k2 = sess.postSend(0, 1, w_sge1, 0);
        e5_occ_before_poll = sess.sqStats(0, 1).occupied_wqebbs;
        e5_pre_poll_status = toString(sess.postSend(0, 1, w_inl3, 0).status);

        sess.ringDoorbell(0, 1, 0);
        pumpPorts(sess, {{0, 1, &p1}, {0, 2, &p2}});
        sess.pollCq(0, 1, 8, 2000);
        e5_r1_reasons = {
            toString(*sess.wqeByKey(k1.key).sq_reclaim_reason),
            toString(*sess.wqeByKey(k2.key).sq_reclaim_reason),
        };

        const auto k3 = sess.postSend(0, 1, w_inl3, 2100);
        const auto k4 = sess.postSend(0, 1, w_inl3, 2100);
        e5_w3_slots = k3.wqebb_slots;
        e5_w4_slots = k4.wqebb_slots;
        sess.ringDoorbell(0, 1, 2100);
        pumpPorts(sess, {{0, 1, &p1}, {0, 2, &p2}}, 2100);
        sess.drainUnsignaledTail(0, 1, 3600);
        e5_drain_ps = *sess.wqeByKey(k3.key).timeline.reclaimed_at_ps;
        e5_r2_reasons = {
            toString(*sess.wqeByKey(k3.key).sq_reclaim_reason),
            toString(*sess.wqeByKey(k4.key).sq_reclaim_reason),
        };

        RdmaSendWr w_td = w_sge1;
        w_td.signaled = false;
        const auto k_td = sess.postSend(0, 2, w_td, 3700);
        sess.ringDoorbell(0, 2, 3700);
        pumpPorts(sess, {{0, 1, &p1}, {0, 2, &p2}}, 3700);
        sess.teardownSq(0, 2, 4100);
        e5_td_ps = *sess.wqeByKey(k_td.key).timeline.reclaimed_at_ps;
        e5_td_reason = toString(*sess.wqeByKey(k_td.key).sq_reclaim_reason);
        recordQuiescent("e5_unsignaled_reclaim_and_wrap", sess);
    }

    // --- E6 + B3: CQE 64/128 format, compression, and owner phase wrap ---
    std::uint64_t e6_u64 = 0, e6_u128 = 0, e6_c64_same = 0, e6_c128_same = 0,
                  e6_c64_alt = 0;
    std::uint64_t e6_titles = 0, e6_minis = 0;
    std::vector<int> e6_phases;
    {
        auto runFormat = [&](RdmaCqeFormatProfile prof,
                             RdmaCqeCompressionMode comp,
                             bool alternate,
                             std::size_t cq_depth,
                             std::vector<int>* phases_out,
                             RdmaCqRuntimeStats* stats_out) {
            FakeNetworkPort p1(16, 50), p2(16, 50);
            RdmaWorkQueueSession sess;
            RdmaCqConfig cq{0, 1, cq_depth, prof, comp, 1, 0, 10, std::nullopt};
            sess.registerCq(cq);
            RdmaSqConfig sq1;
            sq1.endpoint = 0;
            sq1.sq_id = 1;
            sq1.qpn = 10;
            sq1.send_cq_id = 1;
            sq1.network_port = &p1;
            sess.registerSq(sq1);
            RdmaSqConfig sq2 = sq1;
            sq2.sq_id = 2;
            sq2.qpn = 11;
            sq2.network_port = &p2;
            sess.registerSq(sq2);

            for (int wave = 0; wave < 2; ++wave) {
                for (int i = 0; i < 4; ++i) {
                    const int idx = wave * 4 + i;
                    const std::uint64_t sid =
                        (alternate && (idx % 2 == 1)) ? 2 : 1;
                    RdmaSendWr wr;
                    wr.wr_id = static_cast<std::uint64_t>(idx + 1);
                    wr.opcode = RdmaWqeOpcode::RdmaWrite;
                    wr.payload_bytes = 64;
                    wr.inline_data = true;
                    wr.signaled = true;
                    const Picoseconds t =
                        static_cast<Picoseconds>(wave * 1000 + i * 100);
                    sess.postSend(0, sid, wr, t);
                    sess.ringDoorbell(0, sid, t);
                    pumpPorts(sess, {{0, 1, &p1}, {0, 2, &p2}}, t);
                }
                if (cq_depth == 4) {
                    const auto cqes =
                        sess.pollCq(0, 1, 8, 500 + wave * 1000);
                    if (phases_out != nullptr) {
                        for (const auto& c : cqes) {
                            phases_out->push_back(static_cast<int>(c.owner_phase));
                        }
                    }
                }
            }
            if (cq_depth > 4) {
                sess.pollCq(0, 1, 16, 2000);
            }
            *stats_out = sess.cqStats(0, 1);
        };
        RdmaCqRuntimeStats st{};
        runFormat(
            RdmaCqeFormatProfile::Cqe64,
            RdmaCqeCompressionMode::Disabled,
            false,
            4,
            &e6_phases,
            &st);
        e6_u64 = st.physical_bytes_written;
        runFormat(
            RdmaCqeFormatProfile::Cqe128,
            RdmaCqeCompressionMode::Disabled,
            false,
            8,
            nullptr,
            &st);
        e6_u128 = st.physical_bytes_written;
        runFormat(
            RdmaCqeFormatProfile::Cqe64,
            RdmaCqeCompressionMode::MiniCqeSameQueue,
            false,
            8,
            nullptr,
            &st);
        e6_c64_same = st.physical_bytes_written;
        e6_titles = st.title_cqes_written;
        e6_minis = st.mini_cqes_written;
        runFormat(
            RdmaCqeFormatProfile::Cqe128,
            RdmaCqeCompressionMode::MiniCqeSameQueue,
            false,
            8,
            nullptr,
            &st);
        e6_c128_same = st.physical_bytes_written;
        runFormat(
            RdmaCqeFormatProfile::Cqe64,
            RdmaCqeCompressionMode::MiniCqeSameQueue,
            true,
            8,
            nullptr,
            &st);
        e6_c64_alt = st.physical_bytes_written;
    }

    // --- E7 + B5: CQ moderation and completion-channel arming ---
    RdmaCqNotificationEvent n_cnt{}, n_per{}, n_sol{};
    std::size_t e7_total_notifs = 0;
    {
        FakeNetworkPort port(16, 0);
        RdmaWorkQueueSession sess;
        RdmaCqConfig cq{
            0,
            1,
            16,
            RdmaCqeFormatProfile::Cqe64,
            RdmaCqeCompressionMode::Disabled,
            3,
            5000,
            0,
            std::nullopt};
        sess.registerCq(cq);
        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.qpn = 10;
        sq.send_cq_id = 1;
        sq.qpc_lookup_enabled = false;
        sq.network_port = &port;
        sess.registerSq(sq);

        auto emitAt = [&](Picoseconds t, bool sol) {
            RdmaSendWr wr;
            wr.wr_id = t;
            wr.opcode = RdmaWqeOpcode::RdmaWrite;
            wr.payload_bytes = 32;
            wr.inline_data = true;
            wr.signaled = true;
            wr.solicited = sol;
            sess.postSend(0, 1, wr, t);
            sess.ringDoorbell(0, 1, t);
            sess.progress(t);
            for (const auto& ev : port.takeDue(t)) {
                sess.onNetworkEvent(0, 1, ev);
            }
            sess.progress(t);
        };

        sess.armCq(0, 1, false, 0);
        emitAt(1000, false);
        emitAt(2000, false);
        emitAt(3000, false);
        emitAt(3500, false);
        sess.pollCq(0, 1, 16, 3900);

        sess.armCq(0, 1, false, 4000);
        emitAt(5000, false);
        emitAt(6000, false);
        sess.progress(10000);
        sess.pollCq(0, 1, 16, 10500);

        sess.armCq(0, 1, true, 11000);
        emitAt(12000, false);
        emitAt(13000, false);
        emitAt(14000, true);
        sess.progress(19000);
        sess.pollCq(0, 1, 16, 19500);

        e7_total_notifs = sess.cqNotifications().size();
        if (e7_total_notifs == 3) {
            n_cnt = sess.cqNotifications()[0];
            n_per = sess.cqNotifications()[1];
            n_sol = sess.cqNotifications()[2];
        }
        recordQuiescent("e7_cq_moderation_arming", sess);
    }

    // --- E8: WR chain prefix acceptance and CQ overrun ---
    std::size_t e8_acc = 0, e8_bad = 0;
    std::string e8_status;
    std::uint64_t e8_overruns = 0;
    bool e8_fatal = false;
    {
        FakeNetworkPort port(16, 10);
        RdmaWorkQueueSession sess;
        sess.registerCq(makeCq(0, 1, 2));
        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.qpn = 10;
        sq.send_cq_id = 1;
        sq.sq_wr_depth = 3;
        sq.sq_wqebb_capacity = 8;
        sq.qpc_lookup_enabled = false;
        sq.network_port = &port;
        sess.registerSq(sq);

        std::vector<RdmaSendWr> chain(5);
        for (std::size_t i = 0; i < 5; ++i) {
            chain[i].wr_id = i + 1;
            chain[i].opcode = RdmaWqeOpcode::RdmaWrite;
            chain[i].payload_bytes = 32;
            chain[i].inline_data = true;
            chain[i].signaled = true;
        }
        const auto res = sess.postSendChain(0, 1, chain, 0);
        e8_acc = res.accepted.size();
        e8_bad = res.bad_wr_index.value_or(999);
        e8_status = toString(res.status);
        sess.ringDoorbell(0, 1, 0);
        pumpPorts(sess, {{0, 1, &port}});
        e8_overruns = sess.cqStats(0, 1).overruns;
        e8_fatal = sess.fatal();
    }

    // --- Behavioral B1, B2, B4, B6 ---
    bool b1_mono = true, b1_zero_dma = true;
    {
        Picoseconds prev_fetch = 0;
        for (std::uint64_t b : {32ULL, 96ULL, 160ULL, 224ULL}) {
            FakeNetworkPort port(8, 10);
            RdmaWorkQueueSession sess;
            sess.registerCq(makeCq(0, 1, 4));
            RdmaSqConfig sq;
            sq.endpoint = 0;
            sq.sq_id = 1;
            sq.qpn = 10;
            sq.send_cq_id = 1;
            sq.wqe_fetch_per_wqebb_ps = 100;
            sq.qpc_lookup_service_ps = 20;
            sq.payload_dma_per_64b_ps = 80;
            sq.network_port = &port;
            sess.registerSq(sq);
            RdmaSendWr wr;
            wr.opcode = RdmaWqeOpcode::RdmaWrite;
            wr.payload_bytes = b;
            wr.inline_data = true;
            const auto p = sess.postSend(0, 1, wr, 0);
            sess.ringDoorbell(0, 1, 0);
            const auto& r = sess.wqeByKey(p.key);
            const Picoseconds f = *r.timeline.wqe_fetch_end_at_ps
                - *r.timeline.wqe_fetch_begin_at_ps;
            const Picoseconds d = *r.timeline.payload_ready_at_ps
                - *r.timeline.qpc_ready_at_ps;
            if (f <= prev_fetch) {
                b1_mono = false;
            }
            if (d != 0) {
                b1_zero_dma = false;
            }
            prev_fetch = f;
        }
    }

    bool b2_crossover = false;
    {
        auto measure64 = [](bool inl) {
            FakeNetworkPort port(8, 10);
            RdmaWorkQueueSession sess;
            sess.registerCq(makeCq(0, 1, 4));
            RdmaSqConfig sq;
            sq.endpoint = 0;
            sq.sq_id = 1;
            sq.qpn = 10;
            sq.send_cq_id = 1;
            sq.doorbell_service_ps = 100;
            sq.wqe_fetch_per_wqebb_ps = 40;
            sq.qpc_lookup_service_ps = 20;
            sq.payload_dma_per_64b_ps = 120;
            sq.scheduler_service_ps = 10;
            sq.network_port = &port;
            sess.registerSq(sq);
            RdmaSendWr wr;
            wr.opcode = RdmaWqeOpcode::RdmaWrite;
            wr.payload_bytes = 64;
            wr.inline_data = inl;
            wr.sge_count = 1;
            const auto p = sess.postSend(0, 1, wr, 0);
            sess.ringDoorbell(0, 1, 0);
            return *sess.wqeByKey(p.key).timeline.admitted_at_ps;
        };
        b2_crossover = measure64(true) < measure64(false);
    }

    bool b4_mono = true;
    {
        Picoseconds prev_adm = 0;
        for (Picoseconds rtt : {500ULL, 1500ULL, 3000ULL}) {
            FakeNetworkPort port(8, rtt);
            RdmaWorkQueueSession sess;
            sess.registerCq(makeCq(0, 1, 4));
            RdmaSqConfig sq;
            sq.endpoint = 0;
            sq.sq_id = 1;
            sq.qpn = 10;
            sq.send_cq_id = 1;
            sq.doorbell_service_ps = 50;
            sq.wqe_fetch_per_wqebb_ps = 25;
            sq.qpc_lookup_enabled = false;
            sq.scheduler_service_ps = 10;
            sq.network_port = &port;
            sess.registerSq(sq);

            RdmaSendWr w1;
            w1.opcode = RdmaWqeOpcode::RdmaRead;
            w1.payload_bytes = 1024;
            w1.signaled = false;
            RdmaSendWr w2;
            w2.opcode = RdmaWqeOpcode::RdmaWrite;
            w2.payload_bytes = 32;
            w2.inline_data = true;
            w2.fence = true;
            sess.postSend(0, 1, w1, 0);
            const auto p2 = sess.postSend(0, 1, w2, 0);
            sess.ringDoorbell(0, 1, 0);
            pumpPorts(sess, {{0, 1, &port}});
            const Picoseconds adm =
                *sess.wqeByKey(p2.key).timeline.admitted_at_ps;
            if (adm <= prev_adm) {
                b4_mono = false;
            }
            prev_adm = adm;
        }
    }

    bool b6_pcie_cqe128_gt_cqe64 = false;
    {
        auto measurePcieCqe = [](RdmaCqeFormatProfile prof) {
            PcieFabric fabric(defaultPcieFabricConfig());
            FakeNetworkPort port(8, 100);
            RdmaWorkQueueSession sess;
            RdmaCqConfig cq;
            cq.endpoint = 0;
            cq.cq_id = 1;
            cq.cq_depth = 8;
            cq.format_profile = prof;
            cq.pcie_binding = RdmaCqPcieBinding{&fabric, 2, 4, 0, 1};
            sess.registerCq(cq);
            RdmaSqConfig sq;
            sq.endpoint = 0;
            sq.sq_id = 1;
            sq.qpn = 10;
            sq.send_cq_id = 1;
            sq.qpc_lookup_enabled = false;
            sq.network_port = &port;
            sess.registerSq(sq);
            for (int i = 0; i < 4; ++i) {
                RdmaSendWr wr;
                wr.opcode = RdmaWqeOpcode::RdmaWrite;
                wr.payload_bytes = 32;
                wr.inline_data = true;
                sess.postSend(0, 1, wr, 0);
            }
            sess.ringDoorbell(0, 1, 0);
            pumpPorts(sess, {{0, 1, &port}});
            const auto cqes = sess.pollCq(0, 1, 8, 10000000);
            return cqes.back().visible_at_ps;
        };
        b6_pcie_cqe128_gt_cqe64 =
            measurePcieCqe(RdmaCqeFormatProfile::Cqe128)
            > measurePcieCqe(RdmaCqeFormatProfile::Cqe64);
    }

    // --- Refusal controls R1..R10 ---
    FakeNetworkPort dummy_port(8, 10);
    const bool r1 = [&]() {
        RdmaWorkQueueSession s;
        s.registerCq(makeCq(0, 1, 4));
        const bool dup_cq = expectThrows([&]() { s.registerCq(makeCq(0, 1, 4)); });
        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.send_cq_id = 1;
        sq.network_port = &dummy_port;
        s.registerSq(sq);
        const bool dup_sq = expectThrows([&]() { s.registerSq(sq); });
        s.registerRq(RdmaRqConfig{0, 1, 50, 1, 4, 4});
        const bool dup_rq = expectThrows([&]() {
            s.registerRq(RdmaRqConfig{0, 1, 51, 1, 4, 4});
        });
        s.registerSrq(RdmaSrqConfig{0, 1, 1, 4, 4, 0});
        const bool dup_srq = expectThrows([&]() {
            s.registerSrq(RdmaSrqConfig{0, 1, 1, 4, 4, 0});
        });
        return dup_cq && dup_sq && dup_rq && dup_srq;
    }();

    const bool r2 = [&]() {
        RdmaWorkQueueSession s;
        s.registerCq(makeCq(1, 1, 4));  // CQ on endpoint 1 only
        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.send_cq_id = 1;
        sq.network_port = &dummy_port;
        return expectThrows([&]() { s.registerSq(sq); })
            && expectThrows([&]() {
                   s.registerRq(RdmaRqConfig{0, 1, 50, 1, 4, 4});
               });
    }();

    const bool r3 = [&]() {
        RdmaWorkQueueSession s;
        s.registerCq(makeCq(0, 1, 4));
        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.send_cq_id = 1;
        sq.max_inline_bytes = 128;
        sq.network_port = &dummy_port;
        s.registerSq(sq);
        RdmaSendWr w_big;
        w_big.opcode = RdmaWqeOpcode::Send;
        w_big.payload_bytes = 256;
        w_big.inline_data = true;
        RdmaSendWr w_rd;
        w_rd.opcode = RdmaWqeOpcode::RdmaRead;
        w_rd.payload_bytes = 32;
        w_rd.inline_data = true;
        return expectThrows([&]() { s.postSend(0, 1, w_big, 0); })
            && expectThrows([&]() { s.postSend(0, 1, w_rd, 0); });
    }();

    const bool r4 = [&]() {
        RdmaWorkQueueSession s;
        s.registerCq(makeCq(0, 1, 4));
        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.send_cq_id = 1;
        sq.network_port = &dummy_port;
        s.registerSq(sq);
        RdmaSendWr w;
        w.opcode = RdmaWqeOpcode::RdmaWrite;
        w.payload_bytes = 32;
        w.inline_data = true;
        w.ibverbs_entry_at_ps = 200;
        return expectThrows([&]() { s.postSend(0, 1, w, 100); });
    }();

    const bool r5 = [&]() {
        RdmaWorkQueueSession s;
        s.registerCq(makeCq(0, 1, 4));
        s.registerSrq(RdmaSrqConfig{0, 1, 1, 4, 4, 0});
        RdmaRecvWr r_qpn;
        r_qpn.buffer_bytes = 1024;
        r_qpn.forbidden_prebound_qpn = 77;
        RdmaRecvWr r_tr;
        r_tr.buffer_bytes = 1024;
        r_tr.transport_kind = "dcqcn-qp";
        r_tr.transport_object_id = 5;
        return expectThrows([&]() { s.postSrqRecv(0, 1, r_qpn, 0); })
            && expectThrows([&]() { s.postSrqRecv(0, 1, r_tr, 0); });
    }();

    const bool r6 = [&]() {
        FakeNetworkPort p(8, 500);
        RdmaWorkQueueSession s;
        s.registerCq(makeCq(0, 1, 4));
        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.send_cq_id = 1;
        sq.network_port = &p;
        s.registerSq(sq);
        RdmaSendWr w;
        w.opcode = RdmaWqeOpcode::RdmaWrite;
        w.payload_bytes = 32;
        w.inline_data = true;
        w.signaled = false;
        s.postSend(0, 1, w, 0);
        s.ringDoorbell(0, 1, 0);
        s.progress(0);
        return expectThrows([&]() { s.drainUnsignaledTail(0, 1, 100); });
    }();

    const bool r7 = [&]() {
        FakeNetworkPort p(8, 10);
        RdmaWorkQueueSession s;
        s.registerCq(makeCq(0, 1, 4));
        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.send_cq_id = 1;
        sq.network_port = &p;
        s.registerSq(sq);
        RdmaSendWr w;
        w.opcode = RdmaWqeOpcode::RdmaWrite;
        w.payload_bytes = 32;
        w.inline_data = true;
        w.signaled = true;
        s.postSend(0, 1, w, 0);
        s.ringDoorbell(0, 1, 0);
        pumpPorts(s, {{0, 1, &p}});
        // CQE is visible and unpolled -> teardownSq must reject!
        return expectThrows([&]() { s.teardownSq(0, 1, 100); });
    }();

    const bool r8 = [&]() {
        FakeNetworkPort p(8, 10);
        RdmaWorkQueueSession s;
        s.registerCq(makeCq(0, 1, 4));
        s.registerCq(makeCq(1, 2, 4));
        s.registerRq(RdmaRqConfig{1, 1, 200, 2, 4, 4});
        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.send_cq_id = 1;
        sq.network_port = &p;
        s.registerSq(sq);
        RdmaRecvWr rw;
        rw.wr_id = 1;
        rw.buffer_bytes = 256;
        s.postRecv(1, 1, rw, 0);
        RdmaSendWr sw;
        sw.wr_id = 2;
        sw.destination_endpoint = 1;
        sw.destination_qpn = 200;
        sw.payload_bytes = 1024;
        sw.opcode = RdmaWqeOpcode::Send;
        s.postSend(0, 1, sw, 0);
        s.ringDoorbell(0, 1, 0);
        pumpPorts(s, {{0, 1, &p}});
        const auto rcq = s.pollCq(1, 2, 4, 100);
        return rcq.size() == 1
            && rcq[0].status == RdmaCompletionStatus::LocalLengthError
            && s.rxMatches().empty();
    }();

    const bool r9 = [&]() {
        RdmaWorkQueueSession s;
        RdmaCqConfig bad_mod = makeCq(0, 1, 4);
        bad_mod.moderation_max_count = 0;
        RdmaCqConfig bad_fmt = makeCq(0, 2, 4);
        bad_fmt.format_profile = static_cast<RdmaCqeFormatProfile>(99);
        return expectThrows([&]() { s.registerCq(bad_mod); })
            && expectThrows([&]() { s.registerCq(bad_fmt); });
    }();

    const bool r10 = [&]() {
        FakeNetworkPort p(8, 10);
        RdmaWorkQueueSession s;
        s.registerCq(makeCq(0, 1, 4));
        RdmaSqConfig sq;
        sq.endpoint = 0;
        sq.sq_id = 1;
        sq.send_cq_id = 1;
        sq.network_port = &p;
        s.registerSq(sq);
        RdmaSendWr w;
        w.opcode = RdmaWqeOpcode::RdmaWrite;
        w.payload_bytes = 32;
        w.inline_data = true;
        s.postSend(0, 1, w, 0);
        return expectThrows([&]() { s.renderBookkeepingV2Json("nonq"); });
    }();

    auto jsonIntVec = [](const auto& v) {
        std::ostringstream o;
        o << '[';
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i > 0) {
                o << ',';
            }
            o << v[i];
        }
        o << ']';
        return o.str();
    };
    auto jsonStrVec = [](const std::vector<std::string>& v) {
        std::ostringstream o;
        o << '[';
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i > 0) {
                o << ',';
            }
            o << '"' << v[i] << '"';
        }
        o << ']';
        return o.str();
    };

    std::ostringstream out;
    out << "{\n"
        << "  \"bookkeeping_files\": " << jsonStrVec(bk_files) << ",\n"
        << "  \"guards\": {\n"
        << "    \"G4_no_fabricated_ibverbs_entry_and_first_packet_start\": "
        << (g4_ok ? "true" : "false") << ",\n"
        << "    \"G5_standalone_cq_and_ring_conservation\": "
        << (g5_ok ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"exact_oracles\": {\n"
        << "    \"E1_rows\": " << e1_json.str() << ",\n"
        << "    \"E2\": {\n"
        << "      \"cq10_entries\": " << e2_cq10.str() << ",\n"
        << "      \"cq20_entries\": " << e2_cq20.str() << ",\n"
        << "      \"rx_match_count\": " << e2_matches << "\n"
        << "    },\n"
        << "    \"E3\": {\n"
        << "      \"lwm_event_at_ps\": " << e3_lwm_ps << ",\n"
        << "      \"lwm_event_count\": " << e3_lwm_cnt << ",\n"
        << "      \"matched_qpns\": " << jsonIntVec(e3_qpns) << ",\n"
        << "      \"rnr_error_cqe_emitted_on_unsignaled_send\": "
        << (e3_rnr_cqe_on_unsig ? "true" : "false") << ",\n"
        << "      \"rnr_status\": \"" << e3_rnr_status << "\",\n"
        << "      \"rnr_syndrome\": " << e3_rnr_syn << "\n"
        << "    },\n"
        << "    \"E4\": {\n"
        << "      \"wqe1_admitted_at_ps\": " << e4_w1_adm << ",\n"
        << "      \"wqe1_derived_start_latency_ps\": " << e4_w1_dsl << ",\n"
        << "      \"wqe1_first_packet_at_ps\": " << e4_w1_fp << ",\n"
        << "      \"wqe1_ibverbs_entry_at_ps\": " << e4_w1_ibv << ",\n"
        << "      \"wqe1_retired_at_ps\": " << e4_w1_ret << ",\n"
        << "      \"wqe2_admitted_at_ps\": " << e4_w2_adm << ",\n"
        << "      \"wqe2_derived_start_latency_ps\": " << e4_w2_dsl << ",\n"
        << "      \"wqe2_fetch_end_at_ps\": " << e4_w2_fe << ",\n"
        << "      \"wqe2_first_packet_at_ps\": " << e4_w2_fp << ",\n"
        << "      \"wqe2_ibverbs_entry_at_ps\": "
        << (e4_w2_ibv_null ? "null" : "0") << ",\n"
        << "      \"wqe2_retired_at_ps\": " << e4_w2_ret << "\n"
        << "    },\n"
        << "    \"E5\": {\n"
        << "      \"round1_occupied_wqebbs_before_poll\": "
        << e5_occ_before_poll << ",\n"
        << "      \"round1_reclaim_reasons\": " << jsonStrVec(e5_r1_reasons)
        << ",\n"
        << "      \"round1_wqe3_pre_poll_status\": \"" << e5_pre_poll_status
        << "\",\n"
        << "      \"round2_drain_reclaimed_at_ps\": " << e5_drain_ps << ",\n"
        << "      \"round2_reclaim_reasons\": " << jsonStrVec(e5_r2_reasons)
        << ",\n"
        << "      \"round2_wqe3_slots\": " << jsonIntVec(e5_w3_slots) << ",\n"
        << "      \"round2_wqe4_slots\": " << jsonIntVec(e5_w4_slots) << ",\n"
        << "      \"round3_teardown_reason\": \"" << e5_td_reason << "\",\n"
        << "      \"round3_teardown_reclaimed_at_ps\": " << e5_td_ps << "\n"
        << "    },\n"
        << "    \"E6\": {\n"
        << "      \"cqe128_uncompressed_bytes\": " << e6_u128 << ",\n"
        << "      \"cqe64_alternating_2sq_compressed_bytes\": " << e6_c64_alt
        << ",\n"
        << "      \"cqe64_same_sq_compressed_bytes\": " << e6_c64_same << ",\n"
        << "      \"cqe64_same_sq_mini_cqes\": " << e6_minis << ",\n"
        << "      \"cqe64_same_sq_title_cqes\": " << e6_titles << ",\n"
        << "      \"cqe64_uncompressed_bytes\": " << e6_u64 << ",\n"
        << "      \"owner_phases_depth4_over_8_cqes\": " << jsonIntVec(e6_phases)
        << "\n"
        << "    },\n"
        << "    \"E7\": {\n"
        << "      \"count_threshold_fired_at_ps\": " << n_cnt.fired_at_ps
        << ",\n"
        << "      \"count_threshold_qualifying_cqes\": "
        << n_cnt.qualifying_cqe_count << ",\n"
        << "      \"count_threshold_reason\": \"" << toString(n_cnt.reason)
        << "\",\n"
        << "      \"period_timer_fired_at_ps\": " << n_per.fired_at_ps << ",\n"
        << "      \"period_timer_qualifying_cqes\": "
        << n_per.qualifying_cqe_count << ",\n"
        << "      \"period_timer_reason\": \"" << toString(n_per.reason)
        << "\",\n"
        << "      \"solicited_only_fired_at_ps\": " << n_sol.fired_at_ps
        << ",\n"
        << "      \"solicited_only_qualifying_cqes\": "
        << n_sol.qualifying_cqe_count << ",\n"
        << "      \"total_notifications_emitted\": " << e7_total_notifs << "\n"
        << "    },\n"
        << "    \"E8\": {\n"
        << "      \"cq_overrun_count\": " << e8_overruns << ",\n"
        << "      \"cq_overrun_fatal\": " << (e8_fatal ? "true" : "false")
        << ",\n"
        << "      \"wr_chain_accepted_count\": " << e8_acc << ",\n"
        << "      \"wr_chain_bad_wr_index\": " << e8_bad << ",\n"
        << "      \"wr_chain_status\": \"" << e8_status << "\"\n"
        << "    }\n"
        << "  },\n"
        << "  \"behavioral\": {\n"
        << "    \"B1_monotonic_fetch_ps\": " << (b1_mono ? "true" : "false")
        << ",\n"
        << "    \"B1_zero_payload_dma_across_inline\": "
        << (b1_zero_dma ? "true" : "false") << ",\n"
        << "    \"B2_inline_64b_admitted_less_than_sge_64b\": "
        << (b2_crossover ? "true" : "false") << ",\n"
        << "    \"B3_cqe64_same_sq_bytes\": " << e6_c64_same << ",\n"
        << "    \"B3_cqe128_same_sq_bytes\": " << e6_c128_same << ",\n"
        << "    \"B3_alternating_2sq_bytes\": " << e6_c64_alt << ",\n"
        << "    \"B4_strict_fenced_send_admitted_monotonic\": "
        << (b4_mono ? "true" : "false") << ",\n"
        << "    \"B5_burst_fires_on_count_before_period\": "
        << ((n_cnt.reason == RdmaCqNotificationReason::CountThreshold
             && n_cnt.fired_at_ps < 6000)
                ? "true"
                : "false")
        << ",\n"
        << "    \"B5_sparse_fires_on_period_after_first_cqe\": "
        << ((n_per.reason == RdmaCqNotificationReason::PeriodTimer
             && n_per.fired_at_ps == 10000)
                ? "true"
                : "false")
        << ",\n"
        << "    \"B6_cqe128_visible_greater_than_cqe64_visible\": "
        << (b6_pcie_cqe128_gt_cqe64 ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"refusal_controls\": {\n"
        << "    \"R1_duplicate_sq_rq_srq_or_cq_id_in_endpoint_registry_rejects\": "
        << (r1 ? "true" : "false") << ",\n"
        << "    \"R2_sq_or_rq_referencing_unknown_or_cross_endpoint_cq_rejects\": "
        << (r2 ? "true" : "false") << ",\n"
        << "    \"R3_inline_payload_exceeding_max_inline_or_on_rdma_read_atomic_rejects\": "
        << (r3 ? "true" : "false") << ",\n"
        << "    \"R4_ibverbs_entry_timestamp_after_posted_timestamp_rejects\": "
        << (r4 ? "true" : "false") << ",\n"
        << "    \"R5_srq_post_prebinding_qpn_or_transport_rejects\": "
        << (r5 ? "true" : "false") << ",\n"
        << "    \"R6_drain_unsignaled_tail_while_inflight_work_active_rejects\": "
        << (r6 ? "true" : "false") << ",\n"
        << "    \"R7_teardown_non_quiescent_queue_with_unpolled_cqe_or_inflight_wqe_rejects\": "
        << (r7 ? "true" : "false") << ",\n"
        << "    \"R8_send_payload_exceeding_posted_rq_buffer_produces_length_error_not_silent_truncation\": "
        << (r8 ? "true" : "false") << ",\n"
        << "    \"R9_invalid_cqe_format_profile_or_zero_moderation_parameters_reject\": "
        << (r9 ? "true" : "false") << ",\n"
        << "    \"R10_bookkeeping_v2_projection_on_non_quiescent_or_overrun_session_rejects\": "
        << (r10 ? "true" : "false") << "\n"
        << "  }\n"
        << "}\n";
    writeText(json_out, out.str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::optional<std::filesystem::path> json_out;
        std::optional<std::filesystem::path> bk_dir;
        for (int idx = 1; idx < argc; idx += 2) {
            if (idx + 1 >= argc) {
                throw std::invalid_argument("missing option value");
            }
            const std::string opt = argv[idx];
            if (opt == "--json-out") {
                json_out = argv[idx + 1];
            } else if (opt == "--bookkeeping-dir") {
                bk_dir = argv[idx + 1];
            } else {
                throw std::invalid_argument("unknown option: " + opt);
            }
        }
        if (!json_out.has_value() || !bk_dir.has_value()) {
            throw std::invalid_argument(
                "requires --json-out <path> and --bookkeeping-dir <dir>");
        }
        return runProbe(*json_out, *bk_dir);
    } catch (const std::exception& err) {
        std::cerr << "simllm_rnic_rdma_wq_registry_probe: " << err.what()
                  << '\n';
        return 2;
    }
}
