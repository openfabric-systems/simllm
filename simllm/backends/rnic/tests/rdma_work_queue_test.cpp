#include "simllm/rnic/rdma_work_queue.h"

#include "fake_network.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace simllm::rnic;
using simllm::rnic::testing::FakeNetworkPort;

void requireTrue(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void pumpUntilIdle(
    RdmaWorkQueueSession& sess,
    std::vector<std::pair<std::pair<std::uint32_t, std::uint64_t>, FakeNetworkPort*>>& ports,
    Picoseconds* now_out = nullptr) {
    Picoseconds now = 0;
    for (int guard = 0; guard < 10000; ++guard) {
        std::optional<Picoseconds> next = sess.nextEventTime();
        for (const auto& item : ports) {
            const auto pn = item.second->nextCompletionTime();
            if (pn.has_value() && (!next.has_value() || *pn < *next)) {
                next = pn;
            }
        }
        if (!next.has_value()) {
            break;
        }
        if (*next < now) {
            now = *next;
        } else {
            now = *next;
        }
        for (const auto& item : ports) {
            for (const auto& ev : item.second->takeDue(now)) {
                sess.onNetworkEvent(item.first.first, item.first.second, ev);
            }
        }
        sess.progress(now);
    }
    if (now_out != nullptr) {
        *now_out = now;
    }
}

void testSharedCqAndRqSrqMatching() {
    FakeNetworkPort net_sq1(16, 1000);
    FakeNetworkPort net_sq2(16, 1000);
    FakeNetworkPort net_sq3(16, 1000);

    RdmaWorkQueueSession sess;
    RdmaCqConfig cq10;
    cq10.endpoint = 0;
    cq10.cq_id = 10;
    cq10.cq_depth = 8;
    cq10.cqe_write_service_ps = 50;
    sess.registerCq(cq10);

    RdmaCqConfig cq20;
    cq20.endpoint = 1;
    cq20.cq_id = 20;
    cq20.cq_depth = 8;
    cq20.cqe_write_service_ps = 50;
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
    sq1.network_port = &net_sq1;
    sess.registerSq(sq1);

    RdmaSqConfig sq2 = sq1;
    sq2.sq_id = 2;
    sq2.qpn = 102;
    sq2.network_port = &net_sq2;
    sess.registerSq(sq2);

    RdmaRqConfig rq1;
    rq1.endpoint = 1;
    rq1.rq_id = 1;
    rq1.qpn = 201;
    rq1.recv_cq_id = 20;
    rq1.rq_depth = 4;
    sess.registerRq(rq1);

    RdmaSqConfig sq3 = sq1;
    sq3.endpoint = 1;
    sq3.sq_id = 3;
    sq3.qpn = 201;
    sq3.send_cq_id = 20;
    sq3.network_port = &net_sq3;
    sess.registerSq(sq3);

    RdmaRecvWr rwr1;
    rwr1.wr_id = 9001;
    rwr1.buffer_bytes = 4096;
    RdmaRecvWr rwr2 = rwr1;
    rwr2.wr_id = 9002;
    requireTrue(
        sess.postRecv(1, 1, rwr1, 0).status == RdmaPostStatus::Accepted,
        "postRecv 1 failed");
    requireTrue(
        sess.postRecv(1, 1, rwr2, 0).status == RdmaPostStatus::Accepted,
        "postRecv 2 failed");

    RdmaSendWr swr1;
    swr1.wr_id = 1001;
    swr1.destination_endpoint = 1;
    swr1.destination_qpn = 201;
    swr1.payload_bytes = 1024;
    swr1.opcode = RdmaWqeOpcode::SendWithImm;
    swr1.imm_data = 0xABCD0001U;
    requireTrue(
        sess.postSend(0, 1, swr1, 0).status == RdmaPostStatus::Accepted,
        "postSend sq1 failed");
    sess.ringDoorbell(0, 1, 0);

    RdmaSendWr swr3;
    swr3.wr_id = 3001;
    swr3.destination_endpoint = 0;
    swr3.destination_qpn = 101;
    swr3.payload_bytes = 512;
    swr3.opcode = RdmaWqeOpcode::RdmaWrite;
    requireTrue(
        sess.postSend(1, 3, swr3, 50).status == RdmaPostStatus::Accepted,
        "postSend sq3 failed");
    sess.ringDoorbell(1, 3, 50);

    RdmaSendWr swr2;
    swr2.wr_id = 2001;
    swr2.destination_endpoint = 1;
    swr2.destination_qpn = 201;
    swr2.payload_bytes = 2048;
    swr2.opcode = RdmaWqeOpcode::Send;
    requireTrue(
        sess.postSend(0, 2, swr2, 100).status == RdmaPostStatus::Accepted,
        "postSend sq2 failed");
    sess.ringDoorbell(0, 2, 100);

    std::vector<std::pair<std::pair<std::uint32_t, std::uint64_t>, FakeNetworkPort*>>
        ports = {{{0, 1}, &net_sq1}, {{0, 2}, &net_sq2}, {{1, 3}, &net_sq3}};
    Picoseconds end_ps = 0;
    pumpUntilIdle(sess, ports, &end_ps);

    const auto c10 = sess.pollCq(0, 10, 16, 1600);
    const auto c20 = sess.pollCq(1, 20, 16, 1600);
    requireTrue(c10.size() == 2, "expected 2 CQEs on shared CQ 10");
    requireTrue(c20.size() == 3, "expected 3 CQEs on shared CQ 20");
    requireTrue(c20[0].is_responder && c20[0].byte_count == 1024, "c20[0]");
    requireTrue(!c20[1].is_responder && c20[1].byte_count == 0, "c20[1]");
    requireTrue(c20[2].is_responder && c20[2].byte_count == 2048, "c20[2]");
    requireTrue(sess.quiescent(), "session must be quiescent");
    const std::string json = sess.renderBookkeepingV2Json("unit-sess");
    requireTrue(
        json.find("\"simllm-rnic-bookkeeping-v2\"") != std::string::npos,
        "missing bookkeeping v2 schema");
}

void testCompressionModerationAndUnsignaledDrain() {
    FakeNetworkPort net(16, 100);
    RdmaWorkQueueSession sess;

    RdmaCqConfig cq;
    cq.endpoint = 0;
    cq.cq_id = 1;
    cq.cq_depth = 16;
    cq.format_profile = RdmaCqeFormatProfile::Cqe64;
    cq.compression_mode = RdmaCqeCompressionMode::MiniCqeSameQueue;
    cq.moderation_max_count = 3;
    cq.moderation_period_ps = 5000;
    cq.cqe_write_service_ps = 10;
    sess.registerCq(cq);

    RdmaSqConfig sq;
    sq.endpoint = 0;
    sq.sq_id = 1;
    sq.qpn = 11;
    sq.send_cq_id = 1;
    sq.sq_wr_depth = 16;
    sq.sq_wqebb_capacity = 16;
    sq.doorbell_service_ps = 50;
    sq.wqe_fetch_per_wqebb_ps = 10;
    sq.qpc_lookup_enabled = false;
    sq.scheduler_service_ps = 10;
    sq.network_port = &net;
    sess.registerSq(sq);

    sess.armCq(0, 1, false, 0);
    for (std::uint64_t i = 0; i < 8; ++i) {
        RdmaSendWr wr;
        wr.wr_id = 100 + i;
        wr.opcode = RdmaWqeOpcode::RdmaWrite;
        wr.payload_bytes = 64;
        wr.inline_data = true;
        wr.signaled = true;
        requireTrue(
            sess.postSend(0, 1, wr, 0).status == RdmaPostStatus::Accepted,
            "post compressed write");
    }
    sess.ringDoorbell(0, 1, 0);
    std::vector<std::pair<std::pair<std::uint32_t, std::uint64_t>, FakeNetworkPort*>>
        ports = {{{0, 1}, &net}};
    pumpUntilIdle(sess, ports);

    const RdmaCqRuntimeStats stats = sess.cqStats(0, 1);
    requireTrue(stats.title_cqes_written == 1, "expected 1 title CQE");
    requireTrue(stats.mini_cqes_written == 7, "expected 7 mini CQEs");
    requireTrue(
        stats.physical_bytes_written == 120,
        "expected 120 compressed CQE bytes");
    requireTrue(
        sess.cqNotifications().size() == 1
            && sess.cqNotifications()[0].reason
                == RdmaCqNotificationReason::CountThreshold,
        "expected 1 count-threshold notification");
    const auto polled = sess.pollCq(0, 1, 16, 1000);
    requireTrue(polled.size() == 8, "expected 8 polled CQEs");

    // Unsignaled tail drain.
    RdmaSendWr uwr;
    uwr.wr_id = 999;
    uwr.opcode = RdmaWqeOpcode::RdmaWrite;
    uwr.payload_bytes = 32;
    uwr.inline_data = true;
    uwr.signaled = false;
    requireTrue(
        sess.postSend(0, 1, uwr, 1000).status == RdmaPostStatus::Accepted,
        "post unsignaled tail");
    sess.ringDoorbell(0, 1, 1000);
    pumpUntilIdle(sess, ports);
    requireTrue(!sess.quiescent(), "unsignaled tail still occupies SQ");
    requireTrue(
        sess.drainUnsignaledTail(0, 1, 2000) == 1,
        "drainUnsignaledTail count");
    requireTrue(sess.quiescent(), "quiescent after modeled drain");
}

}  // namespace

int main() {
    try {
        testSharedCqAndRqSrqMatching();
        testCompressionModerationAndUnsignaledDrain();
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "simllm_rnic_rdma_work_queue_test failed: " << err.what()
                  << '\n';
        return 1;
    }
}
