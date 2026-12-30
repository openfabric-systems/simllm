#include "simllm/rnic/rnic_hw_pipeline.h"

#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace simllm::rnic;

template <typename Fn>
bool checkRefused(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

std::string uintVecJson(const std::vector<std::uint64_t>& v) {
    std::ostringstream oss;
    oss << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

std::string u32VecJson(const std::vector<std::uint32_t>& v) {
    std::ostringstream oss;
    oss << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

std::string picosecVecJson(const std::vector<Picoseconds>& v) {
    std::ostringstream oss;
    oss << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

bool verifyAllFaultsCarryMetadata(
    const std::vector<FaultRecord>& faults,
    std::size_t& total_checked) {
    for (const auto& f : faults) {
        try {
            validateFaultRecord(f);
        } catch (const std::exception&) {
            return false;
        }
        ++total_checked;
    }
    return true;
}

}  // namespace

int main() {
    std::size_t total_faults_checked = 0;
    bool all_faults_valid = true;
    bool one_sided_rq_guard = true;
    bool pfc_conservation_guard = true;

    // ---------------- E1 ----------------
    HwQpMetrics e1_send_m{};
    Picoseconds e1_send_req_cqe = 0;
    Picoseconds e1_send_resp_cqe = 0;
    std::size_t e1_send_resp_cqe_cnt = 0;
    {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 10;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 20;
        HwQpConfig q1;
        q1.endpoint_id = 1;
        q1.qpn = 20;
        q1.peer_endpoint_id = 0;
        q1.peer_qpn = 10;
        q1.initial_rq_posted = 1;
        s.addQp(q0);
        s.addQp(q1);

        HwWorkRequest wr;
        wr.wr_id = 100;
        wr.endpoint_id = 0;
        wr.qpn = 10;
        wr.opcode = HwPipelineOpcode::Send;
        wr.payload_bytes = 2048;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();

        e1_send_m = s.qpMetrics(0, 10);
        const auto req_c = s.endpointCqes(0, false, true);
        const auto resp_c = s.endpointCqes(1, true, false);
        e1_send_req_cqe = req_c.at(0).visible_at_ps;
        e1_send_resp_cqe_cnt = resp_c.size();
        e1_send_resp_cqe = resp_c.at(0).visible_at_ps;
        if (e1_send_m.rq_consumed != 1) {
            one_sided_rq_guard = false;
        }
    }

    HwQpMetrics e1_read_m{};
    Picoseconds e1_read_req_cqe = 0;
    std::size_t e1_read_resp_cqe_cnt = 0;
    {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 10;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 20;
        HwQpConfig q1;
        q1.endpoint_id = 1;
        q1.qpn = 20;
        q1.peer_endpoint_id = 0;
        q1.peer_qpn = 10;
        q1.initial_rq_posted = 3;
        s.addQp(q0);
        s.addQp(q1);

        HwWorkRequest wr;
        wr.wr_id = 101;
        wr.endpoint_id = 0;
        wr.qpn = 10;
        wr.opcode = HwPipelineOpcode::RdmaRead;
        wr.payload_bytes = 2048;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();

        e1_read_m = s.qpMetrics(0, 10);
        const auto req_c = s.endpointCqes(0, false, true);
        const auto resp_c = s.endpointCqes(1, true, false);
        e1_read_req_cqe = req_c.at(0).visible_at_ps;
        e1_read_resp_cqe_cnt = resp_c.size();
        if (e1_read_m.rq_consumed != 0 || s.qpMetrics(1, 20).rq_remaining != 3) {
            one_sided_rq_guard = false;
        }
    }

    HwQpMetrics e1_atomic_m{};
    Picoseconds e1_atomic_req_cqe = 0;
    std::size_t e1_atomic_resp_cqe_cnt = 0;
    {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 10;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 20;
        HwQpConfig q1;
        q1.endpoint_id = 1;
        q1.qpn = 20;
        q1.peer_endpoint_id = 0;
        q1.peer_qpn = 10;
        q1.initial_rq_posted = 3;
        s.addQp(q0);
        s.addQp(q1);

        HwWorkRequest wr;
        wr.wr_id = 102;
        wr.endpoint_id = 0;
        wr.qpn = 10;
        wr.opcode = HwPipelineOpcode::AtomicFetchAdd;
        wr.payload_bytes = 8;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();

        e1_atomic_m = s.qpMetrics(0, 10);
        const auto req_c = s.endpointCqes(0, false, true);
        const auto resp_c = s.endpointCqes(1, true, false);
        e1_atomic_req_cqe = req_c.at(0).visible_at_ps;
        e1_atomic_resp_cqe_cnt = resp_c.size();
        if (e1_atomic_m.rq_consumed != 0 || s.qpMetrics(1, 20).rq_remaining != 3) {
            one_sided_rq_guard = false;
        }
    }

    // ---------------- E2 ----------------
    std::vector<std::uint32_t> e2_grants;
    Picoseconds e2_mac_done_ps = 0;
    std::uint64_t e2_qp101_rate = 0;
    std::uint64_t e2_qp102_rate = 0;
    {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        ep0.mac_wire_bps = 400000000000ULL;
        ep0.mtu_bytes = 952;
        ep0.data_header_bytes = 48;
        ep0.wqe_decode_ps = 0;
        ep0.context_lookup_ps = 0;
        ep0.dma_ps_per_64b = 0;
        HwEndpointConfig ep1 = ep0;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        RnicCcReactionConfig rxn;
        rxn.enabled = true;
        rxn.ceiling_bps = 400000000000ULL;
        rxn.floor_bps = 10000000000ULL;
        rxn.alpha_init_ppm = 1000000ULL;
        rxn.alpha_gain_ppm = 1000000ULL;
        rxn.alpha_update_ps = 50000000ULL;
        rxn.increase_step_bps = 100000000ULL;
        rxn.increase_interval_ps = 50000000ULL;

        for (std::uint32_t qpn : {101U, 102U}) {
            HwQpConfig q0;
            q0.endpoint_id = 0;
            q0.qpn = qpn;
            q0.peer_endpoint_id = 1;
            q0.peer_qpn = qpn;
            q0.dcqcn_reaction = rxn;
            HwQpConfig q1;
            q1.endpoint_id = 1;
            q1.qpn = qpn;
            q1.peer_endpoint_id = 0;
            q1.peer_qpn = qpn;
            q1.initial_rq_posted = 4;
            s.addQp(q0);
            s.addQp(q1);

            HwWorkRequest wr;
            wr.wr_id = qpn;
            wr.endpoint_id = 0;
            wr.qpn = qpn;
            wr.opcode = HwPipelineOpcode::RdmaWrite;
            wr.payload_bytes = 1904;  // 2 * (952 + 48) = 2 * 1000 B wire packets
            s.submitWorkRequest(wr);
        }
        s.runUntilQuiescent();
        const auto em0 = s.endpointMetrics(0);
        e2_grants = em0.mac_grant_qpn_sequence;
        e2_mac_done_ps = em0.last_mac_done_at_ps;
        if (s.qpMetrics(0, 101).rq_consumed != 0
            || s.qpMetrics(0, 102).rq_consumed != 0) {
            one_sided_rq_guard = false;
        }

        s.deliverCnp(0, 101, e2_mac_done_ps);
        s.runUntilQuiescent();
        e2_qp101_rate = s.qpMetrics(0, 101).current_rate_bps;
        e2_qp102_rate = s.qpMetrics(0, 102).current_rate_bps;
    }

    // ---------------- E3 ----------------
    const Picoseconds e3_quanta_10_100g_ps =
        pfcQuantaToDurationPs(10, 100000000000ULL);
    if (e3_quanta_10_100g_ps != 51200) {
        pfc_conservation_guard = false;
    }
    HwEndpointMetrics e3_rx_m{};
    bool e3_prio0_blocked = false;
    std::string e3_drop_loc;
    std::string e3_drop_reason;
    std::string e3_drop_evidence;
    {
        RnicHwTxRxSession s(350000);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        ep0.mac_wire_bps = 100000000000ULL;
        ep0.mtu_bytes = 1952;
        ep0.data_header_bytes = 48;
        ep0.wqe_decode_ps = 0;
        ep0.context_lookup_ps = 0;
        ep0.dma_ps_per_64b = 0;
        ep0.cqe_prod_ps = 0;
        ep0.pfc_enabled = true;

        HwEndpointConfig ep1 = ep0;
        ep1.endpoint_id = 1;
        HwPfcPriorityConfig p3;
        p3.enabled = true;
        p3.priority = 3;
        p3.xoff_threshold_bytes = 4000;
        p3.xon_threshold_bytes = 2000;
        p3.headroom_bytes = 2000;
        p3.drain_bps = 40000000000ULL;
        p3.pause_quanta = 125;
        p3.refresh_quanta = 100;
        ep1.pfc_priorities.push_back(p3);

        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        // Priority 3 QP
        HwQpConfig q0_p3;
        q0_p3.endpoint_id = 0;
        q0_p3.qpn = 30;
        q0_p3.peer_endpoint_id = 1;
        q0_p3.peer_qpn = 30;
        q0_p3.priority = 3;
        HwQpConfig q1_p3 = q0_p3;
        q1_p3.endpoint_id = 1;
        q1_p3.peer_endpoint_id = 0;
        s.addQp(q0_p3);
        s.addQp(q1_p3);

        // Priority 0 QP
        HwQpConfig q0_p0;
        q0_p0.endpoint_id = 0;
        q0_p0.qpn = 10;
        q0_p0.peer_endpoint_id = 1;
        q0_p0.peer_qpn = 10;
        q0_p0.priority = 0;
        HwQpConfig q1_p0 = q0_p0;
        q1_p0.endpoint_id = 1;
        q1_p0.peer_endpoint_id = 0;
        s.addQp(q0_p0);
        s.addQp(q1_p0);

        // 5 packets of 2000 B wire bytes on Priority 3 at t=0
        HwWorkRequest wr_burst;
        wr_burst.wr_id = 1;
        wr_burst.endpoint_id = 0;
        wr_burst.qpn = 30;
        wr_burst.opcode = HwPipelineOpcode::RdmaWrite;
        wr_burst.payload_bytes = 5ULL * 1952ULL;
        wr_burst.post_at_ps = 0;
        s.submitWorkRequest(wr_burst);

        // Priority 0 packet posted at t = 1,250,000 ps (while Priority 3 is paused!)
        HwWorkRequest wr_p0;
        wr_p0.wr_id = 2;
        wr_p0.endpoint_id = 0;
        wr_p0.qpn = 10;
        wr_p0.opcode = HwPipelineOpcode::RdmaWrite;
        wr_p0.payload_bytes = 1952ULL;
        wr_p0.post_at_ps = 1250000ULL;
        s.submitWorkRequest(wr_p0);

        s.runUntilQuiescent();
        e3_rx_m = s.endpointMetrics(1);
        const auto p0_m = s.qpMetrics(0, 10);
        // Priority 0 starts at 1,250,000 + 160,000 TX + 350,000 wire = 1,760,000 ps
        e3_prio0_blocked = (p0_m.last_packet_rx_arrived_ps != 1760000ULL);
        all_faults_valid = all_faults_valid
            && verifyAllFaultsCarryMetadata(s.faults(), total_faults_checked);
        for (const auto& f : s.faults()) {
            if (f.reason == "pfc_headroom_overflow") {
                e3_drop_loc = f.location;
                e3_drop_reason = f.reason;
                e3_drop_evidence = f.evidence_label;
            }
        }
        if (e3_rx_m.xoff_frames_emitted != 1 || e3_rx_m.xon_frames_emitted != 1) {
            pfc_conservation_guard = false;
        }
    }

    // ---------------- E4 ----------------
    // E4a: PSN NAK recovery (4-packet SEND, PSN 1 dropped on first attempt)
    HwQpMetrics e4_nak_m{};
    std::string e4_nak_cqe_status;
    std::uint64_t e4_nak_ctrl_faults = 0;
    std::uint64_t e4_nak_asserted_faults = 0;
    {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 1;
        q0.retry_enabled = true;
        q0.rto_ps = 500000;
        q0.max_retry_cnt = 3;
        HwQpConfig q1;
        q1.endpoint_id = 1;
        q1.qpn = 1;
        q1.peer_endpoint_id = 0;
        q1.peer_qpn = 1;
        q1.initial_rq_posted = 1;
        s.addQp(q0);
        s.addQp(q1);

        FaultInjectorConfig inj;
        inj.mode = FaultInjectionMode::DeterministicFirstAttemptPsns;
        inj.boundary = FaultBoundary::WireSwitch;
        inj.first_attempt_psns = {1U};
        inj.reason = "injected_wire_drop";
        s.configureFaultInjector(inj);

        HwWorkRequest wr;
        wr.wr_id = 401;
        wr.endpoint_id = 0;
        wr.qpn = 1;
        wr.opcode = HwPipelineOpcode::Send;
        wr.payload_bytes = 4096;  // 4 * 1024 B packets (PSN 0..3)
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();

        e4_nak_m = s.qpMetrics(0, 1);
        e4_nak_cqe_status = hwCqeStatusLabel(s.endpointCqes(0, false, true).at(0).status);
        all_faults_valid = all_faults_valid
            && verifyAllFaultsCarryMetadata(s.faults(), total_faults_checked);
        for (const auto& f : s.faults()) {
            if (f.evidence_class == DropEvidenceProvenance::Controlled) {
                ++e4_nak_ctrl_faults;
            } else if (f.evidence_class == DropEvidenceProvenance::Asserted) {
                ++e4_nak_asserted_faults;
            }
        }
    }

    // E4b: RTO tail recovery (4-packet SEND, PSN 3 tail dropped on first attempt)
    HwQpMetrics e4_rto_m{};
    std::string e4_rto_cqe_status;
    std::uint64_t e4_rto_ctrl_faults = 0;
    std::uint64_t e4_rto_inferred_faults = 0;
    {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 1;
        q0.retry_enabled = true;
        q0.rto_ps = 100000;
        q0.max_retry_cnt = 3;
        HwQpConfig q1;
        q1.endpoint_id = 1;
        q1.qpn = 1;
        q1.peer_endpoint_id = 0;
        q1.peer_qpn = 1;
        q1.initial_rq_posted = 1;
        s.addQp(q0);
        s.addQp(q1);

        FaultInjectorConfig inj;
        inj.mode = FaultInjectionMode::DeterministicIndices;
        inj.boundary = FaultBoundary::WireSwitch;
        inj.packet_indices = {3ULL};  // tail PSN 3 on initial send
        inj.reason = "injected_tail_drop";
        s.configureFaultInjector(inj);

        HwWorkRequest wr;
        wr.wr_id = 402;
        wr.endpoint_id = 0;
        wr.qpn = 1;
        wr.opcode = HwPipelineOpcode::Send;
        wr.payload_bytes = 4096;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();

        e4_rto_m = s.qpMetrics(0, 1);
        e4_rto_cqe_status = hwCqeStatusLabel(s.endpointCqes(0, false, true).at(0).status);
        all_faults_valid = all_faults_valid
            && verifyAllFaultsCarryMetadata(s.faults(), total_faults_checked);
        for (const auto& f : s.faults()) {
            if (f.evidence_class == DropEvidenceProvenance::Controlled) {
                ++e4_rto_ctrl_faults;
            } else if (f.evidence_class == DropEvidenceProvenance::Inferred) {
                ++e4_rto_inferred_faults;
            }
        }
    }

    // E4c: Persistent loss -> ERR
    HwQpMetrics e4_err_m{};
    std::string e4_err_cqe_status;
    {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 1;
        q0.retry_enabled = true;
        q0.rto_ps = 50000;
        q0.max_retry_cnt = 2;
        HwQpConfig q1;
        q1.endpoint_id = 1;
        q1.qpn = 1;
        q1.peer_endpoint_id = 0;
        q1.peer_qpn = 1;
        q1.initial_rq_posted = 1;
        s.addQp(q0);
        s.addQp(q1);

        FaultInjectorConfig inj;
        inj.mode = FaultInjectionMode::BernoulliPpm;
        inj.boundary = FaultBoundary::WireSwitch;
        inj.drop_ppm = 1000000ULL;
        inj.seed = 7;
        inj.reason = "persistent_blackhole";
        s.configureFaultInjector(inj);

        HwWorkRequest wr;
        wr.wr_id = 403;
        wr.endpoint_id = 0;
        wr.qpn = 1;
        wr.opcode = HwPipelineOpcode::Send;
        wr.payload_bytes = 1024;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();

        e4_err_m = s.qpMetrics(0, 1);
        e4_err_cqe_status = hwCqeStatusLabel(s.endpointCqes(0, false, true).at(0).status);
        all_faults_valid = all_faults_valid
            && verifyAllFaultsCarryMetadata(s.faults(), total_faults_checked);
    }

    // ---------------- E5 ----------------
    HwQpMetrics e5_rec_m{};
    std::string e5_rec_cqe_status;
    std::uint64_t e5_rec_asserted = 0;
    {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 1;
        q0.retry_enabled = true;
        q0.rto_ps = 500000;
        q0.rnr_backoff_ps = 20000;
        q0.max_rnr_retry = 2;
        HwQpConfig q1;
        q1.endpoint_id = 1;
        q1.qpn = 1;
        q1.peer_endpoint_id = 0;
        q1.peer_qpn = 1;
        q1.initial_rq_posted = 0;
        s.addQp(q0);
        s.addQp(q1);

        // Post RQ after first arrival (arrives at ~22000 ps), during 20000 ps RNR backoff
        s.postReceive(1, 1, 1, 30000);

        HwWorkRequest wr;
        wr.wr_id = 501;
        wr.endpoint_id = 0;
        wr.qpn = 1;
        wr.opcode = HwPipelineOpcode::Send;
        wr.payload_bytes = 1024;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();

        e5_rec_m = s.qpMetrics(0, 1);
        e5_rec_cqe_status = hwCqeStatusLabel(s.endpointCqes(0, false, true).at(0).status);
        all_faults_valid = all_faults_valid
            && verifyAllFaultsCarryMetadata(s.faults(), total_faults_checked);
        for (const auto& f : s.faults()) {
            if (f.evidence_class == DropEvidenceProvenance::Asserted) {
                ++e5_rec_asserted;
            }
        }
    }

    HwQpMetrics e5_exh_m{};
    std::string e5_exh_cqe_status;
    {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 1;
        q0.retry_enabled = true;
        q0.rto_ps = 500000;
        q0.rnr_backoff_ps = 10000;
        q0.max_rnr_retry = 2;
        HwQpConfig q1;
        q1.endpoint_id = 1;
        q1.qpn = 1;
        q1.peer_endpoint_id = 0;
        q1.peer_qpn = 1;
        q1.initial_rq_posted = 0;
        s.addQp(q0);
        s.addQp(q1);

        HwWorkRequest wr;
        wr.wr_id = 502;
        wr.endpoint_id = 0;
        wr.qpn = 1;
        wr.opcode = HwPipelineOpcode::Send;
        wr.payload_bytes = 1024;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();

        e5_exh_m = s.qpMetrics(0, 1);
        e5_exh_cqe_status = hwCqeStatusLabel(s.endpointCqes(0, false, true).at(0).status);
        all_faults_valid = all_faults_valid
            && verifyAllFaultsCarryMetadata(s.faults(), total_faults_checked);
    }

    // ---------------- E6 ----------------
    auto runBoundaryDropTest = [&](const FaultInjectorConfig& cfg, std::size_t n_pkts) {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 1;
        q0.retry_enabled = false;
        HwQpConfig q1 = q0;
        q1.endpoint_id = 1;
        q1.peer_endpoint_id = 0;
        s.addQp(q0);
        s.addQp(q1);

        s.configureFaultInjector(cfg);
        HwWorkRequest wr;
        wr.wr_id = 600;
        wr.endpoint_id = 0;
        wr.qpn = 1;
        wr.opcode = HwPipelineOpcode::RdmaWrite;
        wr.payload_bytes = n_pkts * 1024ULL;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();
        all_faults_valid = all_faults_valid
            && verifyAllFaultsCarryMetadata(s.faults(), total_faults_checked);
        return s.droppedIndicesAt(cfg.boundary);
    };

    FaultInjectorConfig e6_tx_cfg;
    e6_tx_cfg.mode = FaultInjectionMode::DeterministicIndices;
    e6_tx_cfg.boundary = FaultBoundary::TxPipeline;
    e6_tx_cfg.packet_indices = {1ULL, 4ULL};
    const auto e6_tx_drops = runBoundaryDropTest(e6_tx_cfg, 8);

    FaultInjectorConfig e6_rx_cfg;
    e6_rx_cfg.mode = FaultInjectionMode::ContiguousBurst;
    e6_rx_cfg.boundary = FaultBoundary::RxPipeline;
    e6_rx_cfg.burst_start_index = 2;
    e6_rx_cfg.burst_length = 4;
    const auto e6_rx_drops = runBoundaryDropTest(e6_rx_cfg, 8);

    FaultInjectorConfig e6_b0;
    e6_b0.mode = FaultInjectionMode::BernoulliPpm;
    e6_b0.boundary = FaultBoundary::WireSwitch;
    e6_b0.drop_ppm = 0;
    e6_b0.seed = 20261230ULL;
    const auto e6_b0_drops = runBoundaryDropTest(e6_b0, 400);

    FaultInjectorConfig e6_b250k = e6_b0;
    e6_b250k.drop_ppm = 250000ULL;
    const auto e6_b250k_a = runBoundaryDropTest(e6_b250k, 400);
    const auto e6_b250k_b = runBoundaryDropTest(e6_b250k, 400);
    const bool e6_repeat_eq = (e6_b250k_a == e6_b250k_b) && !e6_b250k_a.empty();

    FaultInjectorConfig e6_b1m = e6_b0;
    e6_b1m.drop_ppm = 1000000ULL;
    const auto e6_b1m_drops = runBoundaryDropTest(e6_b1m, 400);

    // ---------------- E7 ----------------
    PfcFrameEnvelope e7_frame{};
    Picoseconds e7_paused_at = 0;
    Picoseconds e7_resumed_at = 0;
    Picoseconds e7_non_paused_delay = 0;
    {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        ep0.mac_wire_bps = 100000000000ULL;
        ep0.mtu_bytes = 952;
        ep0.data_header_bytes = 48;
        ep0.wqe_decode_ps = 0;
        ep0.context_lookup_ps = 0;
        ep0.dma_ps_per_64b = 0;
        ep0.cqe_prod_ps = 0;
        ep0.pfc_enabled = true;
        HwEndpointConfig ep1 = ep0;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q_p0;
        q_p0.endpoint_id = 0;
        q_p0.qpn = 1;
        q_p0.peer_endpoint_id = 1;
        q_p0.peer_qpn = 1;
        q_p0.priority = 0;
        HwQpConfig q_p0_peer = q_p0;
        q_p0_peer.endpoint_id = 1;
        q_p0_peer.peer_endpoint_id = 0;
        s.addQp(q_p0);
        s.addQp(q_p0_peer);

        s.emitPfcPause(1, 0, 3, 10, 1000);

        // Priority-0 packet posted at 2000 ps while priority 3 is paused [1500, 52700]
        HwWorkRequest wr0;
        wr0.wr_id = 700;
        wr0.endpoint_id = 0;
        wr0.qpn = 1;
        wr0.opcode = HwPipelineOpcode::RdmaWrite;
        wr0.payload_bytes = 952;  // 1000 B wire -> 80000 ps at 100G + 500 ps wire
        wr0.post_at_ps = 2000;
        s.submitWorkRequest(wr0);
        s.runUntilQuiescent();

        e7_frame = s.pfcFrames().at(0);
        const auto em0 = s.endpointMetrics(0);
        e7_paused_at = em0.pfc_last_paused_at_ps[3];
        e7_resumed_at = em0.pfc_paused_until_ps[3];
        const Picoseconds expected_p0_arr = 2000ULL + 80000ULL + 500ULL;
        e7_non_paused_delay =
            s.qpMetrics(0, 1).last_packet_rx_arrived_ps - expected_p0_arr;
    }

    // ---------------- E8 ----------------
    auto runFanInStudy = [&](bool enable_dcqcn, bool enable_pfc) {
        RnicHwTxRxSession s(500);
        HwEndpointConfig sender0;
        sender0.endpoint_id = 0;
        sender0.mac_wire_bps = 100000000000ULL;
        sender0.mtu_bytes = 952;
        sender0.data_header_bytes = 48;
        sender0.wqe_decode_ps = 0;
        sender0.context_lookup_ps = 0;
        sender0.dma_ps_per_64b = 0;
        sender0.pfc_enabled = enable_pfc;
        HwEndpointConfig sender1 = sender0;
        sender1.endpoint_id = 1;

        HwEndpointConfig receiver = sender0;
        receiver.endpoint_id = 2;
        if (enable_dcqcn) {
            receiver.dcqcn_notification.enabled = true;
            receiver.dcqcn_notification.threshold_bytes = 4000;
            receiver.dcqcn_notification.cnp_min_interval_ps = 80000;
        }
        if (enable_pfc) {
            HwPfcPriorityConfig p3;
            p3.enabled = true;
            p3.priority = 3;
            p3.xoff_threshold_bytes = 24000;
            p3.xon_threshold_bytes = 12000;
            p3.headroom_bytes = 12000;
            p3.drain_bps = 100000000000ULL;
            p3.pause_quanta = 10;
            p3.refresh_quanta = 8;
            receiver.pfc_priorities.push_back(p3);
        } else {
            receiver.non_pfc_rx_buffer_bytes = 36000;
            receiver.non_pfc_rx_drain_bps = 100000000000ULL;
        }

        s.addEndpoint(sender0);
        s.addEndpoint(sender1);
        s.addEndpoint(receiver);

        RnicCcReactionConfig rxn;
        rxn.enabled = enable_dcqcn;
        rxn.ceiling_bps = 100000000000ULL;
        rxn.floor_bps = 25000000000ULL;
        rxn.alpha_init_ppm = 1000000ULL;
        rxn.alpha_gain_ppm = 1000000ULL;
        rxn.alpha_update_ps = 50000000ULL;
        rxn.increase_step_bps = 100000000ULL;
        rxn.increase_interval_ps = 50000000ULL;

        for (std::uint32_t src : {0U, 1U}) {
            HwQpConfig qs;
            qs.endpoint_id = src;
            qs.qpn = 10 + src;
            qs.peer_endpoint_id = 2;
            qs.peer_qpn = 100 + src;
            qs.priority = 3;
            if (enable_dcqcn) {
                qs.dcqcn_reaction = rxn;
            }
            HwQpConfig qr;
            qr.endpoint_id = 2;
            qr.qpn = 100 + src;
            qr.peer_endpoint_id = src;
            qr.peer_qpn = 10 + src;
            qr.priority = 3;
            s.addQp(qs);
            s.addQp(qr);

            HwWorkRequest wr;
            wr.wr_id = 800 + src;
            wr.endpoint_id = src;
            wr.qpn = 10 + src;
            wr.opcode = HwPipelineOpcode::RdmaWrite;
            wr.payload_bytes = 64ULL * 952ULL;  // 64 * 1000 B packets per sender
            s.submitWorkRequest(wr);
        }
        s.runUntilQuiescent();
        all_faults_valid = all_faults_valid
            && verifyAllFaultsCarryMetadata(s.faults(), total_faults_checked);
        const auto rm = s.endpointMetrics(2);
        const std::uint64_t cuts =
            s.qpMetrics(0, 10).cnp_cuts + s.qpMetrics(1, 11).cnp_cuts;
        const std::uint64_t drops = rm.headroom_drops + rm.rx_buffer_drops;
        return std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>(
            cuts, rm.xoff_frames_emitted, drops);
    };
    const auto [e8_on_cuts, e8_on_xoffs, e8_on_drops] = runFanInStudy(true, true);
    const auto [e8_off_cuts, e8_off_xoffs, e8_off_drops] = runFanInStudy(false, false);
    (void)e8_off_cuts;
    (void)e8_off_xoffs;

    // ---------------- B1: Bernoulli loss ladder [0, 50000, 150000] ----------------
    std::vector<Picoseconds> b1_jcts;
    for (std::uint64_t ppm : {0ULL, 50000ULL, 150000ULL}) {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 1;
        q0.retry_enabled = true;
        q0.rto_ps = 120000;
        q0.max_retry_cnt = 16;
        HwQpConfig q1;
        q1.endpoint_id = 1;
        q1.qpn = 1;
        q1.peer_endpoint_id = 0;
        q1.peer_qpn = 1;
        q1.initial_rq_posted = 1;
        s.addQp(q0);
        s.addQp(q1);

        FaultInjectorConfig inj;
        inj.mode = FaultInjectionMode::BernoulliPpm;
        inj.boundary = FaultBoundary::WireSwitch;
        inj.drop_ppm = ppm;
        inj.seed = 9001ULL;
        s.configureFaultInjector(inj);

        HwWorkRequest wr;
        wr.wr_id = 1;
        wr.endpoint_id = 0;
        wr.qpn = 1;
        wr.opcode = HwPipelineOpcode::Send;
        wr.payload_bytes = 64ULL * 1024ULL;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();
        all_faults_valid = all_faults_valid
            && verifyAllFaultsCarryMetadata(s.faults(), total_faults_checked);
        b1_jcts.push_back(s.endpointCqes(0, false, true).at(0).visible_at_ps);
    }

    // ---------------- B2: Contiguous burst vs spaced 4-packet loss ----------------
    auto runGbnLossPattern = [&](const std::vector<std::uint32_t>& psns) {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 1;
        q0.retry_enabled = true;
        q0.rto_ps = 200000;
        q0.max_retry_cnt = 10;
        HwQpConfig q1;
        q1.endpoint_id = 1;
        q1.qpn = 1;
        q1.peer_endpoint_id = 0;
        q1.peer_qpn = 1;
        q1.initial_rq_posted = 1;
        s.addQp(q0);
        s.addQp(q1);

        FaultInjectorConfig inj;
        inj.mode = FaultInjectionMode::DeterministicFirstAttemptPsns;
        inj.boundary = FaultBoundary::WireSwitch;
        inj.first_attempt_psns = psns;
        s.configureFaultInjector(inj);

        HwWorkRequest wr;
        wr.wr_id = 1;
        wr.endpoint_id = 0;
        wr.qpn = 1;
        wr.opcode = HwPipelineOpcode::Send;
        wr.payload_bytes = 20ULL * 1024ULL;  // 20 packets PSN 0..19
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();
        all_faults_valid = all_faults_valid
            && verifyAllFaultsCarryMetadata(s.faults(), total_faults_checked);
        return std::make_pair(
            s.qpMetrics(0, 1).recovery_episodes,
            s.endpointCqes(0, false, true).at(0).visible_at_ps);
    };
    const auto [b2_burst_ep, b2_burst_jct] = runGbnLossPattern({4U, 5U, 6U, 7U});
    const auto [b2_spaced_ep, b2_spaced_jct] = runGbnLossPattern({2U, 7U, 12U, 17U});

    // ---------------- B3: Headroom ladder [8192, 4096, 1024] ----------------
    std::vector<std::uint64_t> b3_drops;
    for (std::uint64_t headroom : {8192ULL, 4096ULL, 1024ULL}) {
        RnicHwTxRxSession s(600000);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        ep0.mac_wire_bps = 100000000000ULL;
        ep0.mtu_bytes = 1952;
        ep0.data_header_bytes = 48;
        ep0.wqe_decode_ps = 0;
        ep0.context_lookup_ps = 0;
        ep0.dma_ps_per_64b = 0;
        ep0.pfc_enabled = true;
        HwEndpointConfig ep1 = ep0;
        ep1.endpoint_id = 1;
        HwPfcPriorityConfig p3;
        p3.enabled = true;
        p3.priority = 3;
        p3.xoff_threshold_bytes = 4000;
        p3.xon_threshold_bytes = 2000;
        p3.headroom_bytes = headroom;
        p3.drain_bps = 25000000000ULL;
        p3.pause_quanta = 200;
        p3.refresh_quanta = 160;
        ep1.pfc_priorities.push_back(p3);
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 1;
        q0.priority = 3;
        HwQpConfig q1 = q0;
        q1.endpoint_id = 1;
        q1.peer_endpoint_id = 0;
        s.addQp(q0);
        s.addQp(q1);

        HwWorkRequest wr;
        wr.wr_id = 1;
        wr.endpoint_id = 0;
        wr.qpn = 1;
        wr.opcode = HwPipelineOpcode::RdmaWrite;
        wr.payload_bytes = 10ULL * 1952ULL;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();
        all_faults_valid = all_faults_valid
            && verifyAllFaultsCarryMetadata(s.faults(), total_faults_checked);
        b3_drops.push_back(s.endpointMetrics(1).headroom_drops);
    }

    // ---------------- B4: Multi-QP [1, 2, 4] RR aggregation to line rate ----------------
    std::vector<Picoseconds> b4_makespans;
    for (std::uint32_t n_qp : {1U, 2U, 4U}) {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        ep0.mac_wire_bps = 400000000000ULL;
        ep0.mtu_bytes = 952;
        ep0.data_header_bytes = 48;
        ep0.wqe_decode_ps = 0;
        ep0.context_lookup_ps = 0;
        ep0.dma_ps_per_64b = 0;
        HwEndpointConfig ep1 = ep0;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        const std::uint64_t pkts_per_qp = 256ULL / n_qp;
        for (std::uint32_t i = 0; i < n_qp; ++i) {
            HwQpConfig q0;
            q0.endpoint_id = 0;
            q0.qpn = 10 + i;
            q0.peer_endpoint_id = 1;
            q0.peer_qpn = 10 + i;
            q0.wire_bps_per_qp = 100000000000ULL;  // 100 Gbit/s per QP -> 4 QPs saturate 400G MAC
            HwQpConfig q1 = q0;
            q1.endpoint_id = 1;
            q1.peer_endpoint_id = 0;
            s.addQp(q0);
            s.addQp(q1);

            HwWorkRequest wr;
            wr.wr_id = 100 + i;
            wr.endpoint_id = 0;
            wr.qpn = 10 + i;
            wr.opcode = HwPipelineOpcode::RdmaWrite;
            wr.payload_bytes = pkts_per_qp * 952ULL;
            s.submitWorkRequest(wr);
        }
        s.runUntilQuiescent();
        b4_makespans.push_back(s.endpointMetrics(0).last_mac_done_at_ps);
    }

    // ---------------- B5: RDMA READ 2x wire delta vs RDMA WRITE 1x arrival delta ----------------
    std::vector<Picoseconds> b5_read_cqes;
    std::vector<Picoseconds> b5_write_arrivals;
    for (Picoseconds w_ps : {500ULL, 2500ULL, 10000ULL}) {
        {
            RnicHwTxRxSession s(w_ps);
            HwEndpointConfig ep0;
            ep0.endpoint_id = 0;
            HwEndpointConfig ep1;
            ep1.endpoint_id = 1;
            s.addEndpoint(ep0);
            s.addEndpoint(ep1);
            HwQpConfig q0;
            q0.endpoint_id = 0;
            q0.qpn = 1;
            q0.peer_endpoint_id = 1;
            q0.peer_qpn = 1;
            HwQpConfig q1 = q0;
            q1.endpoint_id = 1;
            q1.peer_endpoint_id = 0;
            s.addQp(q0);
            s.addQp(q1);

            HwWorkRequest wr;
            wr.wr_id = 1;
            wr.endpoint_id = 0;
            wr.qpn = 1;
            wr.opcode = HwPipelineOpcode::RdmaRead;
            wr.payload_bytes = 2048;
            s.submitWorkRequest(wr);
            s.runUntilQuiescent();
            b5_read_cqes.push_back(s.endpointCqes(0, false, true).at(0).visible_at_ps);
        }
        {
            RnicHwTxRxSession s(w_ps);
            HwEndpointConfig ep0;
            ep0.endpoint_id = 0;
            HwEndpointConfig ep1;
            ep1.endpoint_id = 1;
            s.addEndpoint(ep0);
            s.addEndpoint(ep1);
            HwQpConfig q0;
            q0.endpoint_id = 0;
            q0.qpn = 1;
            q0.peer_endpoint_id = 1;
            q0.peer_qpn = 1;
            HwQpConfig q1 = q0;
            q1.endpoint_id = 1;
            q1.peer_endpoint_id = 0;
            s.addQp(q0);
            s.addQp(q1);

            HwWorkRequest wr;
            wr.wr_id = 1;
            wr.endpoint_id = 0;
            wr.qpn = 1;
            wr.opcode = HwPipelineOpcode::RdmaWrite;
            wr.payload_bytes = 2048;
            s.submitWorkRequest(wr);
            s.runUntilQuiescent();
            b5_write_arrivals.push_back(s.qpMetrics(0, 1).last_packet_rx_arrived_ps);
        }
    }

    // ---------------- B6: Narrow vs wide PFC XON/XOFF hysteresis ----------------
    auto runHysteresisOscillation = [&](std::uint64_t xon_bytes) {
        RnicHwTxRxSession s(10000);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        ep0.mac_wire_bps = 100000000000ULL;
        ep0.mtu_bytes = 952;
        ep0.data_header_bytes = 48;
        ep0.wqe_decode_ps = 0;
        ep0.context_lookup_ps = 0;
        ep0.dma_ps_per_64b = 0;
        ep0.pfc_enabled = true;
        HwEndpointConfig ep1 = ep0;
        ep1.endpoint_id = 1;
        HwPfcPriorityConfig p3;
        p3.enabled = true;
        p3.priority = 3;
        p3.xoff_threshold_bytes = 8000;
        p3.xon_threshold_bytes = xon_bytes;
        p3.headroom_bytes = 8000;
        p3.drain_bps = 60000000000ULL;
        p3.pause_quanta = 80;
        p3.refresh_quanta = 60;
        ep1.pfc_priorities.push_back(p3);
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);

        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 1;
        q0.priority = 3;
        HwQpConfig q1 = q0;
        q1.endpoint_id = 1;
        q1.peer_endpoint_id = 0;
        s.addQp(q0);
        s.addQp(q1);

        HwWorkRequest wr;
        wr.wr_id = 1;
        wr.endpoint_id = 0;
        wr.qpn = 1;
        wr.opcode = HwPipelineOpcode::RdmaWrite;
        wr.payload_bytes = 60ULL * 952ULL;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();
        const auto m = s.endpointMetrics(1);
        return m.xoff_frames_emitted + m.xoff_refreshes_emitted + m.xon_frames_emitted;
    };
    const std::uint64_t b6_narrow_frames = runHysteresisOscillation(7000);
    const std::uint64_t b6_wide_frames = runHysteresisOscillation(2000);

    // ---------------- R1..R10 refusal controls ----------------
    const bool r1 = checkRefused([] {
        HwPfcPriorityConfig p;
        p.enabled = true;
        p.xoff_threshold_bytes = 4000;
        p.xon_threshold_bytes = 4000;
        validateHwPfcPriorityConfig(p);
    });
    const bool r2 = checkRefused([] {
        HwPfcPriorityConfig p;
        p.priority = 8;
        validateHwPfcPriorityConfig(p);
    });
    const bool r3 = checkRefused([] {
        FaultInjectorConfig f;
        f.mode = FaultInjectionMode::BernoulliPpm;
        f.drop_ppm = 1000001ULL;
        validateFaultInjectorConfig(f);
    });
    const bool r4 = checkRefused([] {
        HwEndpointConfig ep;
        ep.mtu_bytes = 0;
        validateHwEndpointConfig(ep);
    }) && checkRefused([] {
        HwEndpointConfig ep;
        ep.mac_wire_bps = 0;
        validateHwEndpointConfig(ep);
    });
    const bool r5 = checkRefused([] {
        FaultInjectorConfig f;
        f.mode = FaultInjectionMode::ContiguousBurst;
        f.burst_length = 0;
        validateFaultInjectorConfig(f);
    });
    const bool r6 = checkRefused([] {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        HwEndpointConfig ep1;
        ep1.endpoint_id = 1;
        s.addEndpoint(ep0);
        s.addEndpoint(ep1);
        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 1;
        q0.peer_qpn = 1;
        q0.retry_enabled = true;
        q0.rto_ps = 10000;
        q0.max_retry_cnt = 0;
        HwQpConfig q1;
        q1.endpoint_id = 1;
        q1.qpn = 1;
        q1.peer_endpoint_id = 0;
        q1.peer_qpn = 1;
        s.addQp(q0);
        s.addQp(q1);
        FaultInjectorConfig inj;
        inj.mode = FaultInjectionMode::BernoulliPpm;
        inj.boundary = FaultBoundary::WireSwitch;
        inj.drop_ppm = 1000000ULL;
        s.configureFaultInjector(inj);
        HwWorkRequest wr;
        wr.wr_id = 1;
        wr.endpoint_id = 0;
        wr.qpn = 1;
        wr.opcode = HwPipelineOpcode::RdmaWrite;
        wr.payload_bytes = 512;
        s.submitWorkRequest(wr);
        s.runUntilQuiescent();
        s.submitWorkRequest(wr);
    });
    const bool r7 = checkRefused([] {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        ep0.pfc_enabled = false;
        s.addEndpoint(ep0);
        PfcFrameEnvelope f;
        f.dst_endpoint = 0;
        f.class_enable_vec = 1;
        f.class_quanta[0] = 10;
        s.deliverPfcFrame(f, 0);
    });
    const bool r8 = checkRefused([] {
        RnicHwTxRxSession s(500);
        HwEndpointConfig ep0;
        ep0.endpoint_id = 0;
        s.addEndpoint(ep0);
        HwQpConfig q0;
        q0.endpoint_id = 0;
        q0.qpn = 1;
        q0.peer_endpoint_id = 0;
        q0.peer_qpn = 1;
        s.addQp(q0);
        s.deliverCnp(0, 1, 0);
    });
    const bool r9 = checkRefused([] {
        HwQpConfig q;
        q.retry_enabled = true;
        q.rto_ps = 0;
        validateHwQpConfig(q);
    });
    const bool r10 = checkRefused([] {
        FaultRecord rec;
        rec.boundary = FaultBoundary::None;
        rec.reason = "missing_loc";
        rec.evidence_class = DropEvidenceProvenance::Controlled;
        rec.evidence_label = "controlled";
        validateFaultRecord(rec);
    }) && checkRefused([] {
        FaultRecord rec;
        rec.boundary = FaultBoundary::RxPipeline;
        rec.location = "rx_pipeline";
        rec.reason = "";
        rec.evidence_class = DropEvidenceProvenance::Controlled;
        rec.evidence_label = "controlled";
        validateFaultRecord(rec);
    });

    std::cout
        << "{\n"
        << "  \"guards\": {\n"
        << "    \"G4_every_loss_reports_location_reason_and_evidence_class\": "
        << (all_faults_valid && total_faults_checked > 0 ? "true" : "false") << ",\n"
        << "    \"G4_total_faults_verified\": " << total_faults_checked << ",\n"
        << "    \"G5_one_sided_never_consumes_rq_while_send_consumes_one_rq_or_rnrs\": "
        << (one_sided_rq_guard ? "true" : "false") << ",\n"
        << "    \"G6_pfc_xoff_xon_hysteresis_and_quanta_conservation\": "
        << (pfc_conservation_guard ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"exact_oracles\": {\n"
        << "    \"E1\": {\n"
        << "      \"send_2048b\": {\n"
        << "        \"packets_sent\": " << e1_send_m.packets_sent << ",\n"
        << "        \"requester_cqe_at_ps\": " << e1_send_req_cqe << ",\n"
        << "        \"requester_tx_dma_bytes\": " << e1_send_m.requester_tx_dma_bytes << ",\n"
        << "        \"responder_cqe_at_ps\": " << e1_send_resp_cqe << ",\n"
        << "        \"responder_cqe_count\": " << e1_send_resp_cqe_cnt << ",\n"
        << "        \"rq_consumed\": " << e1_send_m.rq_consumed << ",\n"
        << "        \"total_wire_bytes\": " << e1_send_m.total_wire_bytes << "\n"
        << "      },\n"
        << "      \"rdma_read_2048b\": {\n"
        << "        \"packets_sent\": " << e1_read_m.packets_sent << ",\n"
        << "        \"read_response_packets\": " << e1_read_m.read_response_packets << ",\n"
        << "        \"requester_cqe_at_ps\": " << e1_read_req_cqe << ",\n"
        << "        \"requester_tx_dma_bytes\": " << e1_read_m.requester_tx_dma_bytes << ",\n"
        << "        \"responder_cqe_count\": " << e1_read_resp_cqe_cnt << ",\n"
        << "        \"rq_consumed\": " << e1_read_m.rq_consumed << ",\n"
        << "        \"total_wire_bytes\": " << e1_read_m.total_wire_bytes << "\n"
        << "      },\n"
        << "      \"atomic_faa_8b\": {\n"
        << "        \"packets_sent\": " << e1_atomic_m.packets_sent << ",\n"
        << "        \"requester_cqe_at_ps\": " << e1_atomic_req_cqe << ",\n"
        << "        \"requester_tx_dma_bytes\": " << e1_atomic_m.requester_tx_dma_bytes << ",\n"
        << "        \"responder_cqe_count\": " << e1_atomic_resp_cqe_cnt << ",\n"
        << "        \"rq_consumed\": " << e1_atomic_m.rq_consumed << ",\n"
        << "        \"total_wire_bytes\": " << e1_atomic_m.total_wire_bytes << "\n"
        << "      }\n"
        << "    },\n"
        << "    \"E2\": {\n"
        << "      \"grant_qpn_sequence\": " << u32VecJson(e2_grants) << ",\n"
        << "      \"post_cnp_qp101_rate_bps\": " << e2_qp101_rate << ",\n"
        << "      \"post_cnp_qp102_rate_bps\": " << e2_qp102_rate << ",\n"
        << "      \"total_mac_done_at_ps\": " << e2_mac_done_ps << "\n"
        << "    },\n"
        << "    \"E3\": {\n"
        << "      \"headroom_drop_evidence\": \"" << e3_drop_evidence << "\",\n"
        << "      \"headroom_drop_location\": \"" << e3_drop_loc << "\",\n"
        << "      \"headroom_drop_reason\": \"" << e3_drop_reason << "\",\n"
        << "      \"headroom_drops\": " << e3_rx_m.headroom_drops << ",\n"
        << "      \"pause_duration_10_quanta_100g_ps\": " << e3_quanta_10_100g_ps << ",\n"
        << "      \"prio0_blocked_by_prio3_xoff\": " << (e3_prio0_blocked ? "true" : "false") << ",\n"
        << "      \"xoff_frames_emitted\": " << e3_rx_m.xoff_frames_emitted << ",\n"
        << "      \"xoff_refreshes_emitted\": " << e3_rx_m.xoff_refreshes_emitted << ",\n"
        << "      \"xon_frames_emitted\": " << e3_rx_m.xon_frames_emitted << "\n"
        << "    },\n"
        << "    \"E4\": {\n"
        << "      \"psn_nak_recovery\": {\n"
        << "        \"asserted_nak_faults\": " << e4_nak_asserted_faults << ",\n"
        << "        \"controlled_wire_faults\": " << e4_nak_ctrl_faults << ",\n"
        << "        \"cqe_status\": \"" << e4_nak_cqe_status << "\",\n"
        << "        \"naks_received\": " << e4_nak_m.naks_received << ",\n"
        << "        \"retransmitted_packets\": " << e4_nak_m.retransmitted_packets << "\n"
        << "      },\n"
        << "      \"rto_tail_recovery\": {\n"
        << "        \"controlled_wire_faults\": " << e4_rto_ctrl_faults << ",\n"
        << "        \"cqe_status\": \"" << e4_rto_cqe_status << "\",\n"
        << "        \"inferred_rto_faults\": " << e4_rto_inferred_faults << ",\n"
        << "        \"retransmitted_packets\": " << e4_rto_m.retransmitted_packets << ",\n"
        << "        \"timeouts\": " << e4_rto_m.timeouts << "\n"
        << "      },\n"
        << "      \"persistent_loss_err\": {\n"
        << "        \"cqe_status\": \"" << e4_err_cqe_status << "\",\n"
        << "        \"qp_state\": \"" << hwQpStateLabel(e4_err_m.state) << "\",\n"
        << "        \"timeouts\": " << e4_err_m.timeouts << "\n"
        << "      }\n"
        << "    },\n"
        << "    \"E5\": {\n"
        << "      \"rnr_single_recovery\": {\n"
        << "        \"asserted_rnr_faults\": " << e5_rec_asserted << ",\n"
        << "        \"cqe_status\": \"" << e5_rec_cqe_status << "\",\n"
        << "        \"rnr_naks\": " << e5_rec_m.rnr_naks << ",\n"
        << "        \"rq_consumed\": " << e5_rec_m.rq_consumed << "\n"
        << "      },\n"
        << "      \"rnr_exhaustion\": {\n"
        << "        \"cqe_status\": \"" << e5_exh_cqe_status << "\",\n"
        << "        \"qp_state\": \"" << hwQpStateLabel(e5_exh_m.state) << "\",\n"
        << "        \"rnr_naks\": " << e5_exh_m.rnr_naks << "\n"
        << "      }\n"
        << "    },\n"
        << "    \"E6\": {\n"
        << "      \"bernoulli_1m_ppm_drops\": " << e6_b1m_drops.size() << ",\n"
        << "      \"bernoulli_repeat_identical\": " << (e6_repeat_eq ? "true" : "false") << ",\n"
        << "      \"bernoulli_zero_ppm_drops\": " << e6_b0_drops.size() << ",\n"
        << "      \"burst_rx_dropped_indices\": " << uintVecJson(e6_rx_drops) << ",\n"
        << "      \"deterministic_tx_dropped_indices\": " << uintVecJson(e6_tx_drops) << "\n"
        << "    },\n"
        << "    \"E7\": {\n"
        << "      \"class_enable_vec\": " << e7_frame.class_enable_vec << ",\n"
        << "      \"ethertype\": " << e7_frame.ethertype << ",\n"
        << "      \"non_paused_priority_delay_ps\": " << e7_non_paused_delay << ",\n"
        << "      \"opcode\": " << e7_frame.opcode << ",\n"
        << "      \"peer_paused_at_ps\": " << e7_paused_at << ",\n"
        << "      \"peer_resumed_at_ps\": " << e7_resumed_at << ",\n"
        << "      \"wire_frame_bytes\": " << e7_frame.wire_frame_bytes << "\n"
        << "    },\n"
        << "    \"E8\": {\n"
        << "      \"dcqcn_off_pfc_off_drops\": " << e8_off_drops << ",\n"
        << "      \"dcqcn_off_pfc_off_drops_positive\": " << (e8_off_drops > 0 ? "true" : "false") << ",\n"
        << "      \"dcqcn_on_cnp_cuts\": " << e8_on_cuts << ",\n"
        << "      \"dcqcn_on_cnp_cuts_positive\": " << (e8_on_cuts > 0 ? "true" : "false") << ",\n"
        << "      \"dcqcn_on_drops\": " << e8_on_drops << ",\n"
        << "      \"dcqcn_on_pfc_xoff_frames\": " << e8_on_xoffs << "\n"
        << "    }\n"
        << "  },\n"
        << "  \"behavioral_instances\": {\n"
        << "    \"B1_jcts_ps\": " << picosecVecJson(b1_jcts) << ",\n"
        << "    \"B2\": {\n"
        << "      \"burst_episodes\": " << b2_burst_ep << ",\n"
        << "      \"burst_jct_ps\": " << b2_burst_jct << ",\n"
        << "      \"spaced_episodes\": " << b2_spaced_ep << ",\n"
        << "      \"spaced_jct_ps\": " << b2_spaced_jct << "\n"
        << "    },\n"
        << "    \"B3_headroom_drops\": " << uintVecJson(b3_drops) << ",\n"
        << "    \"B4_makespans_ps\": " << picosecVecJson(b4_makespans) << ",\n"
        << "    \"B5\": {\n"
        << "      \"read_cqes_ps\": " << picosecVecJson(b5_read_cqes) << ",\n"
        << "      \"write_arrivals_ps\": " << picosecVecJson(b5_write_arrivals) << "\n"
        << "    },\n"
        << "    \"B6\": {\n"
        << "      \"narrow_band_pause_frames\": " << b6_narrow_frames << ",\n"
        << "      \"wide_band_pause_frames\": " << b6_wide_frames << "\n"
        << "    }\n"
        << "  },\n"
        << "  \"refusal_controls\": {\n"
        << "    \"R1_pfc_xon_threshold_at_or_above_xoff_threshold_rejects\": " << (r1 ? "true" : "false") << ",\n"
        << "    \"R2_pfc_priority_index_above_7_rejects\": " << (r2 ? "true" : "false") << ",\n"
        << "    \"R3_bernoulli_drop_ppm_above_one_million_rejects\": " << (r3 ? "true" : "false") << ",\n"
        << "    \"R4_zero_mtu_or_zero_mac_wire_rate_rejects\": " << (r4 ? "true" : "false") << ",\n"
        << "    \"R5_burst_injector_with_zero_burst_length_rejects\": " << (r5 ? "true" : "false") << ",\n"
        << "    \"R6_submitting_wqe_to_qp_in_err_state_rejects\": " << (r6 ? "true" : "false") << ",\n"
        << "    \"R7_delivering_pfc_frame_when_pfc_disabled_rejects\": " << (r7 ? "true" : "false") << ",\n"
        << "    \"R8_delivering_cnp_when_dcqcn_adapter_disabled_rejects\": " << (r8 ? "true" : "false") << ",\n"
        << "    \"R9_enabling_retry_transport_with_zero_rto_rejects\": " << (r9 ? "true" : "false") << ",\n"
        << "    \"R10_fault_record_with_missing_location_or_reason_rejects\": " << (r10 ? "true" : "false") << "\n"
        << "  }\n"
        << "}\n";
    return 0;
}
