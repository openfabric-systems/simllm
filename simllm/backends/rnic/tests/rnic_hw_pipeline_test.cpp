#include "simllm/rnic/rnic_hw_pipeline.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace simllm::rnic;

void requireTrue(bool condition, const char* label) {
    if (!condition) {
        std::cerr << "Assertion failed: " << label << "\n";
        std::abort();
    }
}

template <typename Fn>
void expectThrows(Fn&& fn, const char* label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "Expected exception was not thrown for: " << label << "\n";
        std::abort();
    }
}

void testExactPipelineStages() {
    // SEND 2048 B
    {
        RnicHwTxRxSession session(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        session.addEndpoint(ep0);
        session.addEndpoint(ep1);

        HwQpConfig qp0;
        qp0.endpoint_id = 0;
        qp0.qpn = 10;
        qp0.peer_endpoint_id = 1;
        qp0.peer_qpn = 20;
        HwQpConfig qp1;
        qp1.endpoint_id = 1;
        qp1.qpn = 20;
        qp1.peer_endpoint_id = 0;
        qp1.peer_qpn = 10;
        qp1.initial_rq_posted = 1;
        session.addQp(qp0);
        session.addQp(qp1);

        HwWorkRequest wr;
        wr.wr_id = 1;
        wr.endpoint_id = 0;
        wr.qpn = 10;
        wr.opcode = HwPipelineOpcode::Send;
        wr.payload_bytes = 2048;
        session.submitWorkRequest(wr);
        session.runUntilQuiescent();

        const auto m0 = session.qpMetrics(0, 10);
        const auto req_cqes = session.endpointCqes(0, false, true);
        const auto resp_cqes = session.endpointCqes(1, true, false);
        requireTrue(m0.packets_sent == 2, "send packets_sent");
        requireTrue(m0.requester_tx_dma_bytes == 2048, "send tx_dma_bytes");
        requireTrue(m0.total_wire_bytes == 2208, "send total_wire_bytes");
        requireTrue(m0.rq_consumed == 1, "send rq_consumed");
        requireTrue(resp_cqes.size() == 1, "send resp_cqes.size");
        requireTrue(resp_cqes[0].visible_at_ps == 44150, "send resp_cqe_ps");
        requireTrue(req_cqes.size() == 1, "send req_cqes.size");
        requireTrue(req_cqes[0].visible_at_ps == 45610, "send req_cqe_ps");
    }

    // RDMA READ 2048 B
    {
        RnicHwTxRxSession session(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        session.addEndpoint(ep0);
        session.addEndpoint(ep1);

        HwQpConfig qp0;
        qp0.endpoint_id = 0;
        qp0.qpn = 10;
        qp0.peer_endpoint_id = 1;
        qp0.peer_qpn = 20;
        HwQpConfig qp1;
        qp1.endpoint_id = 1;
        qp1.qpn = 20;
        qp1.peer_endpoint_id = 0;
        qp1.peer_qpn = 10;
        qp1.initial_rq_posted = 2;
        session.addQp(qp0);
        session.addQp(qp1);

        HwWorkRequest wr;
        wr.wr_id = 2;
        wr.endpoint_id = 0;
        wr.qpn = 10;
        wr.opcode = HwPipelineOpcode::RdmaRead;
        wr.payload_bytes = 2048;
        session.submitWorkRequest(wr);
        session.runUntilQuiescent();

        const auto m0 = session.qpMetrics(0, 10);
        const auto req_cqes = session.endpointCqes(0, false, true);
        const auto resp_cqes = session.endpointCqes(1, true, false);
        requireTrue(m0.packets_sent == 1, "read packets_sent");
        requireTrue(m0.read_response_packets == 2, "read response_packets");
        requireTrue(m0.requester_tx_dma_bytes == 0, "read tx_dma_bytes");
        requireTrue(m0.total_wire_bytes == 2208, "read total_wire_bytes");
        requireTrue(m0.rq_consumed == 0, "read rq_consumed");
        requireTrue(resp_cqes.empty(), "read resp_cqes.empty");
        requireTrue(req_cqes.size() == 1, "read req_cqes.size");
        requireTrue(req_cqes[0].visible_at_ps == 45930, "read req_cqe_ps");
    }

    // ATOMIC FAA 8 B
    {
        RnicHwTxRxSession session(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        session.addEndpoint(ep0);
        session.addEndpoint(ep1);

        HwQpConfig qp0;
        qp0.endpoint_id = 0;
        qp0.qpn = 10;
        qp0.peer_endpoint_id = 1;
        qp0.peer_qpn = 20;
        HwQpConfig qp1;
        qp1.endpoint_id = 1;
        qp1.qpn = 20;
        qp1.peer_endpoint_id = 0;
        qp1.peer_qpn = 10;
        qp1.initial_rq_posted = 2;
        session.addQp(qp0);
        session.addQp(qp1);

        HwWorkRequest wr;
        wr.wr_id = 3;
        wr.endpoint_id = 0;
        wr.qpn = 10;
        wr.opcode = HwPipelineOpcode::AtomicFetchAdd;
        wr.payload_bytes = 8;
        session.submitWorkRequest(wr);
        session.runUntilQuiescent();

        const auto m0 = session.qpMetrics(0, 10);
        const auto req_cqes = session.endpointCqes(0, false, true);
        const auto resp_cqes = session.endpointCqes(1, true, false);
        requireTrue(m0.packets_sent == 1, "atomic packets_sent");
        requireTrue(m0.requester_tx_dma_bytes == 0, "atomic tx_dma_bytes");
        requireTrue(m0.total_wire_bytes == 148, "atomic total_wire_bytes");
        requireTrue(m0.rq_consumed == 0, "atomic rq_consumed");
        requireTrue(resp_cqes.empty(), "atomic resp_cqes.empty");
        requireTrue(req_cqes.size() == 1, "atomic req_cqes.size");
        requireTrue(req_cqes[0].visible_at_ps == 4110, "atomic req_cqe_ps");
    }
}

void testPfcAndRefusalControls() {
    requireTrue(
        pfcQuantaToDurationPs(10, 100000000000ULL) == 51200,
        "10 quanta @ 100G == 51200 ps");

    expectThrows([] {
        HwPfcPriorityConfig p;
        p.enabled = true;
        p.xoff_threshold_bytes = 2000;
        p.xon_threshold_bytes = 2000;
        validateHwPfcPriorityConfig(p);
    }, "R1");

    expectThrows([] {
        HwPfcPriorityConfig p;
        p.priority = 8;
        validateHwPfcPriorityConfig(p);
    }, "R2");

    expectThrows([] {
        FaultInjectorConfig f;
        f.mode = FaultInjectionMode::BernoulliPpm;
        f.drop_ppm = 1000001ULL;
        validateFaultInjectorConfig(f);
    }, "R3");

    expectThrows([] {
        HwEndpointConfig ep;
        ep.mtu_bytes = 0;
        validateHwEndpointConfig(ep);
    }, "R4_mtu");
    expectThrows([] {
        HwEndpointConfig ep;
        ep.mac_wire_bps = 0;
        validateHwEndpointConfig(ep);
    }, "R4_bps");

    expectThrows([] {
        FaultInjectorConfig f;
        f.mode = FaultInjectionMode::ContiguousBurst;
        f.burst_length = 0;
        validateFaultInjectorConfig(f);
    }, "R5");

    expectThrows([] {
        HwQpConfig q;
        q.retry_enabled = true;
        q.rto_ps = 0;
        validateHwQpConfig(q);
    }, "R9");

    expectThrows([] {
        FaultRecord r;
        r.boundary = FaultBoundary::None;
        r.reason = "x";
        r.evidence_class = DropEvidenceProvenance::Controlled;
        r.evidence_label = "controlled";
        validateFaultRecord(r);
    }, "R10_loc");
    expectThrows([] {
        FaultRecord r;
        r.boundary = FaultBoundary::RxPipeline;
        r.location = "rx_pipeline";
        r.reason = "";
        r.evidence_class = DropEvidenceProvenance::Controlled;
        r.evidence_label = "controlled";
        validateFaultRecord(r);
    }, "R10_reason");
}

void testNakRtoRnrAndErr() {
    RnicHwTxRxSession session(500);
    HwEndpointConfig ep0;
    ep0.endpoint_id = 0;
    HwEndpointConfig ep1;
    ep1.endpoint_id = 1;
    session.addEndpoint(ep0);
    session.addEndpoint(ep1);

    HwQpConfig qp0;
    qp0.endpoint_id = 0;
    qp0.qpn = 1;
    qp0.peer_endpoint_id = 1;
    qp0.peer_qpn = 1;
    qp0.retry_enabled = true;
    qp0.rto_ps = 10000;
    qp0.max_retry_cnt = 2;
    HwQpConfig qp1;
    qp1.endpoint_id = 1;
    qp1.qpn = 1;
    qp1.peer_endpoint_id = 0;
    qp1.peer_qpn = 1;
    qp1.initial_rq_posted = 4;
    session.addQp(qp0);
    session.addQp(qp1);

    FaultInjectorConfig drop_all;
    drop_all.mode = FaultInjectionMode::BernoulliPpm;
    drop_all.boundary = FaultBoundary::WireSwitch;
    drop_all.drop_ppm = 1000000ULL;
    drop_all.seed = 42;
    session.configureFaultInjector(drop_all);

    HwWorkRequest wr;
    wr.wr_id = 99;
    wr.endpoint_id = 0;
    wr.qpn = 1;
    wr.opcode = HwPipelineOpcode::Send;
    wr.payload_bytes = 512;
    session.submitWorkRequest(wr);
    session.runUntilQuiescent();

    const auto m = session.qpMetrics(0, 1);
    requireTrue(m.state == HwQpLifecycleState::Err, "err state");
    requireTrue(m.timeouts == 3, "timeouts == 3");
    const auto req_cqes = session.endpointCqes(0, false, true);
    requireTrue(req_cqes.size() == 1, "err req_cqes.size");
    requireTrue(
        req_cqes[0].status == HwCqeStatus::TransportRetryExceeded,
        "transport_retry_exceeded");

    expectThrows([&] {
        session.submitWorkRequest(wr);
    }, "R6");

    expectThrows([&] {
        PfcFrameEnvelope f;
        f.dst_endpoint = 0;
        f.class_enable_vec = 1;
        f.class_quanta[0] = 10;
        session.deliverPfcFrame(f, 0);
    }, "R7");

    expectThrows([&] {
        session.deliverCnp(0, 1, 0);
    }, "R8");
}

}  // namespace

int main() {
    testExactPipelineStages();
    testPfcAndRefusalControls();
    testNakRtoRnrAndErr();
    std::cout << "simllm_rnic_hw_pipeline_test: PASS\n";
    return 0;
}
