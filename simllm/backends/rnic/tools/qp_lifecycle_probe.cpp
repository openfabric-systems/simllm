#include "simllm/rnic/qp_lifecycle.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace simllm::rnic;

void writeText(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("cannot open output path: " + path.string());
    }
    out << content << '\n';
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

std::string jsonStrVec(const std::vector<std::string>& v) {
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
}

std::vector<std::string> stageStrings(
    const std::vector<HostMemoryTranslationStage>& stages) {
    std::vector<std::string> out;
    out.reserve(stages.size());
    for (const auto st : stages) {
        out.emplace_back(toString(st));
    }
    return out;
}

int runProbe(const std::filesystem::path& json_out) {
    bool g4_ok = true;
    bool g5_ok = true;
    bool g6_ok = true;

    auto verifyGuardsOnSession = [&](const QpLifecycleSession& sess,
                                     bool default_cx7) {
        sess.validateInvariants();
        if (default_cx7 && sess.qpcCacheStats(0).device_memory_hits != 0) {
            g4_ok = false;
        }
        for (const auto& rec : sess.memoryAccesses()) {
            if (rec.object_kind == HostMemoryObjectKind::QpcIcm
                && !rec.translation_stages.empty()) {
                g5_ok = false;
            }
        }
    };

    // --- E1: Full QP state machine and firmware command timeline ---
    Picoseconds e1_init = 0, e1_rtr = 0, e1_rts = 0, e1_sqd_draining = 0,
                e1_sqd_drained = 0, e1_sqd_rts = 0, e1_sqe = 0, e1_sqe_rts = 0,
                e1_err = 0, e1_destroy = 0;
    bool e1_recv_init = false, e1_send_init = true, e1_send_rts = false;
    std::size_t e1_flushed = 0, e1_live_after = 99;
    {
        QpLifecycleSession sess;
        QpEndpointConfig ep;
        ep.endpoint = 0;
        ep.device_owner_id = 1;
        ep.fw_cmd_service_ps = 2000;
        sess.registerEndpoint(ep);
        sess.allocatePd(0, 1);

        QpMemoryRegionConfig mr;
        mr.endpoint = 0;
        mr.pd_id = 1;
        mr.mr_id = 1;
        mr.mkey = 0x1001;
        mr.length_bytes = 4096;
        sess.registerMr(mr, 0);

        QpCreateConfig qp;
        qp.endpoint = 0;
        qp.pd_id = 1;
        qp.qpn = 101;
        sess.createQp(qp, 0);

        e1_init = sess.modifyQpToInit(0, 101, QpInitAttr{}, 1000);
        const auto s_init = sess.qpSnapshot(0, 101);
        e1_recv_init = s_init.recv_posting_allowed;
        e1_send_init = s_init.send_posting_allowed;

        e1_rtr = sess.modifyQpToRtr(
            0, 101, QpRtrAttr{202, 4096, "fe80::2", 2, 4096, 12, 4}, 3000);
        e1_rts = sess.modifyQpToRts(
            0, 101, QpRtsAttr{8192, 14, 7, 6, 4}, 5000);
        e1_send_rts = sess.qpSnapshot(0, 101).send_posting_allowed;

        sess.validatePostSend(0, 101, 1, std::nullopt, std::nullopt, 8000);
        sess.validatePostSend(0, 101, 1, std::nullopt, std::nullopt, 8500);
        e1_sqd_draining = sess.modifyQpToSqd(0, 101, 10000);
        if (sess.qpSnapshot(0, 101).sqd_substate != QpSqdSubstate::Draining) {
            throw std::runtime_error("E1 expected SQD draining");
        }
        sess.retireInflightSend(0, 101, 13000);
        sess.retireInflightSend(0, 101, 13500);
        if (sess.qpSnapshot(0, 101).sqd_substate == QpSqdSubstate::Drained) {
            e1_sqd_drained = 13500;
        }
        e1_sqd_rts = sess.modifyQpSqdToRts(0, 101, 14000);

        e1_sqe = 18000;
        sess.noteRecoverableSendFaultToSqe(0, 101, 18000);
        e1_sqe_rts = sess.modifyQpSqeToRts(0, 101, 19000);

        sess.validatePostRecv(0, 101, 1, 21100);
        sess.validatePostSend(0, 101, 1, std::nullopt, std::nullopt, 21200);
        sess.validatePostSend(0, 101, 1, std::nullopt, std::nullopt, 21300);
        e1_err = sess.modifyQpToErr(0, 101, 22000);
        e1_flushed = sess.qpSnapshot(0, 101).flush_error_count;

        e1_destroy = sess.teardownQp(0, 101, 25000);
        sess.deregisterMr(0, 1, 27000);
        e1_live_after = sess.hostMemory().liveAllocationCount();
        verifyGuardsOnSession(sess, true);
    }

    // --- E2: Manual OOB TCP vs RDMA_CM pairing (RoCEv2 and iWARP) ---
    auto runPairingArm = [&](QpTransportFamily fam, QpPairingMechanism mech) {
        QpLifecycleSession sess;
        QpEndpointConfig e0;
        e0.endpoint = 0;
        e0.device_owner_id = 1;
        e0.transport_family = fam;
        e0.gid = "fe80::100";
        e0.fw_cmd_service_ps = 2000;
        QpEndpointConfig e1 = e0;
        e1.endpoint = 1;
        e1.device_owner_id = 2;
        e1.gid = "fe80::200";
        sess.registerEndpoint(e0);
        sess.registerEndpoint(e1);
        sess.allocatePd(0, 1);
        sess.allocatePd(1, 1);
        QpCreateConfig q0;
        q0.endpoint = 0;
        q0.pd_id = 1;
        q0.qpn = 101;
        QpCreateConfig q1 = q0;
        q1.endpoint = 1;
        q1.qpn = 202;
        sess.createQp(q0, 0);
        sess.createQp(q1, 0);

        QpPairingRequest req;
        req.mechanism = mech;
        req.control_one_way_ps = 5000;
        req.tcp_attr_serialize_ps = 1000;
        const auto out = sess.pairEndpoints(req);
        if (fam == QpTransportFamily::Iwarp) {
            if (!out.tcp_carries_data_plane
                || out.data_transport != QpDataTransportKind::IwarpTcpStream) {
                g6_ok = false;
            }
        } else {
            if (out.tcp_carries_data_plane
                || out.data_transport != QpDataTransportKind::RdmaNativeWire) {
                g6_ok = false;
            }
        }
        verifyGuardsOnSession(sess, true);
        return out;
    };
    const auto e2_roce_tcp =
        runPairingArm(QpTransportFamily::RoceV2, QpPairingMechanism::ManualOobTcp);
    const auto e2_roce_cm =
        runPairingArm(QpTransportFamily::RoceV2, QpPairingMechanism::RdmaCm);
    const auto e2_iwarp_cm =
        runPairingArm(QpTransportFamily::Iwarp, QpPairingMechanism::RdmaCm);
    {
        const auto ib_cm = runPairingArm(
            QpTransportFamily::InfiniBand, QpPairingMechanism::IbCm);
        if (ib_cm.tcp_carries_data_plane) {
            g6_ok = false;
        }
    }

    // --- E3: Failed (MTU mismatch CM_REJ) and timed-out pairing ---
    QpPairingOutcome e3_rej{}, e3_to{};
    std::string e3_ep0_st, e3_ep1_st;
    {
        QpLifecycleSession sess;
        QpEndpointConfig e0;
        e0.endpoint = 0;
        e0.device_owner_id = 1;
        e0.max_path_mtu_bytes = 4096;
        QpEndpointConfig e1 = e0;
        e1.endpoint = 1;
        e1.device_owner_id = 2;
        e1.gid = "fe80::2";
        e1.max_path_mtu_bytes = 2048;
        sess.registerEndpoint(e0);
        sess.registerEndpoint(e1);
        sess.allocatePd(0, 1);
        sess.allocatePd(1, 1);
        QpCreateConfig q0;
        q0.endpoint = 0;
        q0.pd_id = 1;
        q0.qpn = 101;
        QpCreateConfig q1 = q0;
        q1.endpoint = 1;
        q1.qpn = 202;
        sess.createQp(q0, 0);
        sess.createQp(q1, 0);

        QpPairingRequest req;
        req.mechanism = QpPairingMechanism::RdmaCm;
        req.proposed_path_mtu_bytes = 4096;
        e3_rej = sess.pairEndpoints(req);
        e3_ep0_st = toString(sess.qpSnapshot(0, 101).state);
        e3_ep1_st = toString(sess.qpSnapshot(1, 202).state);
    }
    {
        QpLifecycleSession sess;
        QpEndpointConfig e0;
        e0.endpoint = 0;
        e0.device_owner_id = 1;
        QpEndpointConfig e1 = e0;
        e1.endpoint = 1;
        e1.device_owner_id = 2;
        e1.gid = "fe80::2";
        sess.registerEndpoint(e0);
        sess.registerEndpoint(e1);
        sess.allocatePd(0, 1);
        sess.allocatePd(1, 1);
        QpCreateConfig q0;
        q0.endpoint = 0;
        q0.pd_id = 1;
        q0.qpn = 101;
        QpCreateConfig q1 = q0;
        q1.endpoint = 1;
        q1.qpn = 202;
        sess.createQp(q0, 0);
        sess.createQp(q1, 0);

        QpPairingRequest req;
        req.mechanism = QpPairingMechanism::RdmaCm;
        req.responder_unresponsive = true;
        req.cm_retry_timeout_ps = 20000;
        req.max_cm_retries = 3;
        e3_to = sess.pairEndpoints(req);
    }

    // --- E4: PD / MR / MPT / MTT ownership & VirtualHostMemory ---
    std::size_t e4_init_live = 0, e4_init_mpt = 0, e4_init_mtt = 0;
    std::size_t e4_mid_live = 0, e4_mid_mpt = 0, e4_mid_mtt = 0;
    std::size_t e4_end_live = 0, e4_reg_ev = 0, e4_td_ev = 0;
    {
        QpLifecycleSession sess;
        QpEndpointConfig ep;
        ep.endpoint = 0;
        ep.device_owner_id = 1;
        sess.registerEndpoint(ep);
        sess.allocatePd(0, 1);

        QpCreateConfig qp;
        qp.endpoint = 0;
        qp.pd_id = 1;
        qp.qpn = 101;
        sess.createQp(qp, 0);

        QpMemoryRegionConfig mr1;
        mr1.endpoint = 0;
        mr1.pd_id = 1;
        mr1.mr_id = 1;
        mr1.mkey = 0x1101;
        mr1.length_bytes = 16384;
        mr1.page_size_bytes = 4096;
        sess.registerMr(mr1, 0);

        QpMemoryRegionConfig mr2 = mr1;
        mr2.mr_id = 2;
        mr2.mkey = 0x1102;
        mr2.length_bytes = 32768;
        sess.registerMr(mr2, 0);

        e4_init_live = sess.hostMemory().liveAllocationCount();
        e4_init_mpt = sess.totalMptEntries(0);
        e4_init_mtt = sess.totalMttEntries(0);

        sess.deregisterMr(0, 1, 1000);
        e4_mid_live = sess.hostMemory().liveAllocationCount();
        e4_mid_mpt = sess.totalMptEntries(0);
        e4_mid_mtt = sess.totalMttEntries(0);

        sess.teardownQp(0, 101, 2000);
        sess.deregisterMr(0, 2, 5000);
        sess.deallocatePd(0, 1);
        e4_end_live = sess.hostMemory().liveAllocationCount();
        for (const auto& ev : sess.hostMemory().lifecycleEvents()) {
            if (ev.kind == HostMemoryLifecycleKind::Registration) {
                ++e4_reg_ev;
            } else {
                ++e4_td_ev;
            }
        }
        verifyGuardsOnSession(sess, true);
    }

    // --- E5: Separate QPC, WQE, and MPT/MTT cache locality & translations ---
    std::vector<std::string> e5_qpc_st, e5_sq_st, e5_data_st;
    Picoseconds e5_warm_qpc_ps = 0;
    std::uint64_t e5_warm_qpc_reads = 0, e5_warm_wqe_reads = 0,
                  e5_warm_mtt_reads = 0;
    std::uint64_t e5_qpc_ev = 0, e5_mtt_ev = 0;
    {
        QpLifecycleSession sess;
        QpEndpointConfig ep;
        ep.endpoint = 0;
        ep.device_owner_id = 1;
        ep.placement.qpc_sram_entries = 2;
        ep.placement.wqe_sram_entries = 2;
        ep.placement.mpt_mtt_sram_entries = 2;
        ep.placement.sram_hit_ps = 20;
        sess.registerEndpoint(ep);
        sess.allocatePd(0, 1);

        QpMemoryRegionConfig mr;
        mr.endpoint = 0;
        mr.pd_id = 1;
        mr.mr_id = 1;
        mr.mkey = 0x2001;
        mr.length_bytes = 16384;
        sess.registerMr(mr, 0);

        for (std::uint32_t q : {101U, 102U, 103U}) {
            QpCreateConfig qp;
            qp.endpoint = 0;
            qp.pd_id = 1;
            qp.qpn = q;
            sess.createQp(qp, 0);
        }

        const auto cq = sess.accessQpc(0, 101, 0);
        const auto cw = sess.accessSqWqeSlot(0, 101, 0, 10000);
        const auto cd = sess.accessMrData(0, 101, 1, 0, 64, false, 20000);
        e5_qpc_st = stageStrings(cq.translation_stages);
        e5_sq_st = stageStrings(cw.translation_stages);
        e5_data_st = stageStrings(cd.translation_stages);

        const auto q_before = sess.qpcCacheStats(0).pcie_icm_or_metadata_reads;
        const auto w_before = sess.wqeCacheStats(0).pcie_icm_or_metadata_reads;
        const auto m_before = sess.mptMttCacheStats(0).pcie_icm_or_metadata_reads;

        const auto wq = sess.accessQpc(0, 101, 30000);
        sess.accessSqWqeSlot(0, 101, 0, 31000);
        sess.accessMrData(0, 101, 1, 0, 64, false, 32000);

        e5_warm_qpc_ps = wq.latency_ps;
        e5_warm_qpc_reads =
            sess.qpcCacheStats(0).pcie_icm_or_metadata_reads - q_before;
        e5_warm_wqe_reads =
            sess.wqeCacheStats(0).pcie_icm_or_metadata_reads - w_before;
        e5_warm_mtt_reads =
            sess.mptMttCacheStats(0).pcie_icm_or_metadata_reads - m_before;

        // Churn 3 QPs (> qpc_sram_entries = 2) on same MR page 0.
        sess.accessQpc(0, 102, 40000);
        sess.accessMrData(0, 102, 1, 0, 64, false, 45000);
        sess.accessQpc(0, 103, 50000);
        sess.accessMrData(0, 103, 1, 0, 64, false, 55000);
        e5_qpc_ev = sess.qpcCacheStats(0).sram_evictions;
        e5_mtt_ev = sess.mptMttCacheStats(0).sram_evictions;
        verifyGuardsOnSession(sess, true);
    }

    // --- E6 + B5: Three-tier hierarchy CX-7 default vs device_memory ---
    std::uint64_t e6_cx7_dm_hits = 0, e6_3t_dm_hits = 0, e6_3t_re_host = 0;
    bool e6_cx7_re_host = false;
    Picoseconds e6_sram_ps = 0, e6_dm_ps = 0, e6_host_ps = 0;
    {
        // CX-7 default: middle tier disabled.
        QpLifecycleSession sess;
        QpEndpointConfig ep;
        ep.endpoint = 0;
        ep.device_owner_id = 1;
        ep.placement.qpc_sram_entries = 1;
        ep.placement.sram_hit_ps = 20;
        ep.placement.device_memory_enabled = false;
        sess.registerEndpoint(ep);
        sess.allocatePd(0, 1);
        for (std::uint32_t q : {1U, 2U}) {
            QpCreateConfig qp;
            qp.endpoint = 0;
            qp.pd_id = 1;
            qp.qpn = q;
            sess.createQp(qp, 0);
        }
        const auto cold1 = sess.accessQpc(0, 1, 0);
        e6_host_ps = cold1.latency_ps;
        e6_sram_ps = sess.accessQpc(0, 1, 10000).latency_ps;
        sess.accessQpc(0, 2, 20000);  // evicts QP 1
        const auto re1 = sess.accessQpc(0, 1, 30000);
        e6_cx7_re_host = (re1.served_tier == QpContextTier::HostPinnedMemory);
        e6_cx7_dm_hits = sess.qpcCacheStats(0).device_memory_hits;
        verifyGuardsOnSession(sess, true);
    }
    {
        // Explicit 3-tier profile: device_memory enabled.
        QpLifecycleSession sess;
        QpEndpointConfig ep;
        ep.endpoint = 0;
        ep.device_owner_id = 1;
        ep.placement.qpc_sram_entries = 1;
        ep.placement.sram_hit_ps = 20;
        ep.placement.device_memory_enabled = true;
        ep.placement.qpc_device_memory_entries = 4;
        ep.placement.device_memory_hit_ps = 120;
        sess.registerEndpoint(ep);
        sess.allocatePd(0, 1);
        for (std::uint32_t q : {1U, 2U}) {
            QpCreateConfig qp;
            qp.endpoint = 0;
            qp.pd_id = 1;
            qp.qpn = q;
            sess.createQp(qp, 0);
        }
        sess.accessQpc(0, 1, 0);
        sess.accessQpc(0, 2, 10000);  // evicts QP 1 into device_memory
        const auto h_before = sess.qpcCacheStats(0).host_pinned_misses;
        const auto re1 = sess.accessQpc(0, 1, 20000);
        e6_dm_ps = re1.latency_ps;
        e6_3t_dm_hits = sess.qpcCacheStats(0).device_memory_hits;
        e6_3t_re_host = sess.qpcCacheStats(0).host_pinned_misses - h_before;
        verifyGuardsOnSession(sess, false);
    }

    // --- E7: Shared hardware QP across dcqcn, rnic-nn, and rnic-cn ---
    std::set<std::string> e7_hw_hashes;
    std::set<PolicyContextToken> e7_tokens;
    Picoseconds e7_rts_ps = 0;
    {
        const std::vector<std::pair<std::string, PolicyContextToken>> pols = {
            {"dcqcn", 501}, {"rnic-nn", 502}, {"rnic-cn", 503}};
        for (const auto& [pk, tok] : pols) {
            QpLifecycleSession sess;
            QpEndpointConfig e0;
            e0.endpoint = 0;
            e0.device_owner_id = 1;
            QpEndpointConfig e1 = e0;
            e1.endpoint = 1;
            e1.device_owner_id = 2;
            e1.gid = "fe80::2";
            sess.registerEndpoint(e0);
            sess.registerEndpoint(e1);
            sess.allocatePd(0, 1);
            sess.allocatePd(1, 1);
            QpCreateConfig q0;
            q0.endpoint = 0;
            q0.pd_id = 1;
            q0.qpn = 101;
            q0.policy = QpPolicyContext{pk, tok};
            QpCreateConfig q1 = q0;
            q1.endpoint = 1;
            q1.qpn = 202;
            sess.createQp(q0, 0);
            sess.createQp(q1, 0);

            QpPairingRequest req;
            req.mechanism = QpPairingMechanism::ManualOobTcp;
            const auto out = sess.pairEndpoints(req);
            e7_rts_ps = *out.both_rts_at_ps;
            const auto snap = sess.qpSnapshot(0, 101);
            e7_hw_hashes.insert(snap.hardware_qpc_sha256);
            e7_tokens.insert(snap.policy.policy_context_token);
        }
    }

    // --- E8: Compatibility ledger migration ---
    QpMigratedLedgerSummary e8_mig{};
    {
        QpLifecycleSession sess;
        QpEndpointConfig e0;
        e0.endpoint = 0;
        e0.device_owner_id = 1;
        QpEndpointConfig e1 = e0;
        e1.endpoint = 1;
        e1.device_owner_id = 2;
        e1.gid = "fe80::2";
        sess.registerEndpoint(e0);
        sess.registerEndpoint(e1);
        sess.allocatePd(0, 1);
        sess.allocatePd(1, 1);
        QpCreateConfig q0;
        q0.endpoint = 0;
        q0.pd_id = 1;
        q0.qpn = 19;
        q0.policy = QpPolicyContext{"dcqcn", 1900};
        QpCreateConfig q1 = q0;
        q1.endpoint = 1;
        q1.qpn = 29;
        sess.createQp(q0, 0);
        sess.createQp(q1, 0);

        QpPairingRequest req;
        req.initiator_qpn = 19;
        req.responder_qpn = 29;
        sess.pairEndpoints(req);
        e8_mig = sess.migrateCompatibilityLedger("back11-compat-mig", 0, 19, 4, 100);
    }

    // --- Behavioral B1, B2, B3, B4, B5, B6 ---
    bool b1_zero_le_cap = true, b1_inc_gt_cap = false;
    {
        std::vector<std::uint64_t> post_misses;
        std::vector<Picoseconds> total_lat;
        for (std::size_t n :
             {std::size_t{2}, std::size_t{4}, std::size_t{8}, std::size_t{16}}) {
            QpLifecycleSession sess;
            QpEndpointConfig ep;
            ep.endpoint = 0;
            ep.device_owner_id = 1;
            ep.placement.qpc_sram_entries = 4;
            sess.registerEndpoint(ep);
            sess.allocatePd(0, 1);
            for (std::size_t i = 1; i <= n; ++i) {
                QpCreateConfig qp;
                qp.endpoint = 0;
                qp.pd_id = 1;
                qp.qpn = static_cast<std::uint32_t>(100 + i);
                sess.createQp(qp, 0);
            }
            Picoseconds t = 0;
            for (std::size_t i = 1; i <= n; ++i) {
                t = sess.accessQpc(0, static_cast<std::uint32_t>(100 + i), t)
                        .completed_at_ps;
            }
            const auto misses_before = sess.qpcCacheStats(0).host_pinned_misses;
            Picoseconds lat_sum = 0;
            for (int round = 0; round < 2; ++round) {
                for (std::size_t i = 1; i <= n; ++i) {
                    const auto r = sess.accessQpc(
                        0, static_cast<std::uint32_t>(100 + i), t);
                    lat_sum += r.latency_ps;
                    t = r.completed_at_ps;
                }
            }
            const auto dm =
                sess.qpcCacheStats(0).host_pinned_misses - misses_before;
            if (n <= 4 && dm != 0) {
                b1_zero_le_cap = false;
            }
            post_misses.push_back(dm);
            total_lat.push_back(lat_sum);
        }
        b1_inc_gt_cap = (post_misses[2] > 0 && post_misses[3] > post_misses[2]
                         && total_lat[3] > total_lat[2]
                         && total_lat[2] > total_lat[1]);
    }

    bool b2_stride_inc = true;
    {
        std::uint64_t prev_reads = 0;
        for (std::size_t pages :
             {std::size_t{1}, std::size_t{4}, std::size_t{16}}) {
            QpLifecycleSession sess;
            QpEndpointConfig ep;
            ep.endpoint = 0;
            ep.device_owner_id = 1;
            ep.placement.mpt_mtt_sram_entries = 2;
            sess.registerEndpoint(ep);
            sess.allocatePd(0, 1);
            QpMemoryRegionConfig mr;
            mr.endpoint = 0;
            mr.pd_id = 1;
            mr.mr_id = 1;
            mr.mkey = 0x3001;
            mr.length_bytes = 64 * 4096;
            sess.registerMr(mr, 0);
            QpCreateConfig qp;
            qp.endpoint = 0;
            qp.pd_id = 1;
            qp.qpn = 101;
            sess.createQp(qp, 0);
            Picoseconds t = 0;
            for (std::size_t p = 0; p < pages; ++p) {
                t = sess.accessMrData(0, 101, 1, p * 4096ULL, 64, false, t)
                        .completed_at_ps;
            }
            const auto rds =
                sess.mptMttCacheStats(0).pcie_icm_or_metadata_reads;
            if (rds <= prev_reads) {
                b2_stride_inc = false;
            }
            prev_reads = rds;
        }
    }

    bool b3_mono = true, b3_tcp_lt_cm = true;
    {
        Picoseconds prev_tcp = 0, prev_cm = 0;
        for (Picoseconds rtt : {2000ULL, 10000ULL, 50000ULL}) {
            auto runAt = [&](QpPairingMechanism mech) {
                QpLifecycleSession sess;
                QpEndpointConfig e0;
                e0.endpoint = 0;
                e0.device_owner_id = 1;
                QpEndpointConfig e1 = e0;
                e1.endpoint = 1;
                e1.device_owner_id = 2;
                e1.gid = "fe80::2";
                sess.registerEndpoint(e0);
                sess.registerEndpoint(e1);
                sess.allocatePd(0, 1);
                sess.allocatePd(1, 1);
                QpCreateConfig q0;
                q0.endpoint = 0;
                q0.pd_id = 1;
                q0.qpn = 101;
                QpCreateConfig q1 = q0;
                q1.endpoint = 1;
                q1.qpn = 202;
                sess.createQp(q0, 0);
                sess.createQp(q1, 0);
                QpPairingRequest req;
                req.mechanism = mech;
                req.control_one_way_ps = rtt;
                return *sess.pairEndpoints(req).both_rts_at_ps;
            };
            const Picoseconds t_tcp = runAt(QpPairingMechanism::ManualOobTcp);
            const Picoseconds t_cm = runAt(QpPairingMechanism::RdmaCm);
            if (t_tcp <= prev_tcp || t_cm <= prev_cm) {
                b3_mono = false;
            }
            if (t_tcp >= t_cm) {
                b3_tcp_lt_cm = false;
            }
            prev_tcp = t_tcp;
            prev_cm = t_cm;
        }
    }

    bool b4_linear = true;
    {
        std::vector<Picoseconds> tos;
        for (std::uint32_t retries : {0U, 1U, 3U, 7U}) {
            QpLifecycleSession sess;
            QpEndpointConfig e0;
            e0.endpoint = 0;
            e0.device_owner_id = 1;
            QpEndpointConfig e1 = e0;
            e1.endpoint = 1;
            e1.device_owner_id = 2;
            e1.gid = "fe80::2";
            sess.registerEndpoint(e0);
            sess.registerEndpoint(e1);
            sess.allocatePd(0, 1);
            sess.allocatePd(1, 1);
            QpCreateConfig q0;
            q0.endpoint = 0;
            q0.pd_id = 1;
            q0.qpn = 101;
            QpCreateConfig q1 = q0;
            q1.endpoint = 1;
            q1.qpn = 202;
            sess.createQp(q0, 0);
            sess.createQp(q1, 0);
            QpPairingRequest req;
            req.mechanism = QpPairingMechanism::RdmaCm;
            req.responder_unresponsive = true;
            req.cm_retry_timeout_ps = 15000;
            req.max_cm_retries = retries;
            const Picoseconds expected =
                12000ULL + (static_cast<Picoseconds>(retries) + 1ULL) * 15000ULL;
            const Picoseconds obs = sess.pairEndpoints(req).terminal_at_ps;
            if (obs != expected) {
                b4_linear = false;
            }
            tos.push_back(obs);
        }
    }

    const bool b5_order = (e6_sram_ps < e6_dm_ps && e6_dm_ps < e6_host_ps);

    bool b6_mr_zero_qpc = false, b6_qp_zero_mtt = false;
    {
        QpLifecycleSession sess;
        QpEndpointConfig ep;
        ep.endpoint = 0;
        ep.device_owner_id = 1;
        ep.placement.qpc_sram_entries = 2;
        ep.placement.mpt_mtt_sram_entries = 2;
        sess.registerEndpoint(ep);
        sess.allocatePd(0, 1);
        QpMemoryRegionConfig mr;
        mr.endpoint = 0;
        mr.pd_id = 1;
        mr.mr_id = 1;
        mr.mkey = 0x4001;
        mr.length_bytes = 32 * 4096;
        sess.registerMr(mr, 0);
        QpCreateConfig qp;
        qp.endpoint = 0;
        qp.pd_id = 1;
        qp.qpn = 101;
        sess.createQp(qp, 0);
        Picoseconds t = sess.accessQpc(0, 101, 0).completed_at_ps;
        for (std::size_t p = 0; p < 32; ++p) {
            t = sess.accessMrData(0, 101, 1, p * 4096ULL, 64, false, t)
                    .completed_at_ps;
        }
        const auto warm = sess.accessQpc(0, 101, t);
        b6_mr_zero_qpc = (sess.qpcCacheStats(0).sram_evictions == 0
                          && warm.served_tier == QpContextTier::OnDieSram);
    }
    {
        QpLifecycleSession sess;
        QpEndpointConfig ep;
        ep.endpoint = 0;
        ep.device_owner_id = 1;
        ep.placement.qpc_sram_entries = 2;
        ep.placement.mpt_mtt_sram_entries = 2;
        sess.registerEndpoint(ep);
        sess.allocatePd(0, 1);
        QpMemoryRegionConfig mr;
        mr.endpoint = 0;
        mr.pd_id = 1;
        mr.mr_id = 1;
        mr.mkey = 0x4002;
        mr.length_bytes = 4096;
        sess.registerMr(mr, 0);
        for (std::uint32_t q = 1; q <= 32; ++q) {
            QpCreateConfig qp;
            qp.endpoint = 0;
            qp.pd_id = 1;
            qp.qpn = 100 + q;
            sess.createQp(qp, 0);
        }
        Picoseconds t =
            sess.accessMrData(0, 101, 1, 0, 64, false, 0).completed_at_ps;
        for (std::uint32_t q = 1; q <= 32; ++q) {
            t = sess.accessQpc(0, 100 + q, t).completed_at_ps;
        }
        const auto warm = sess.accessMrData(0, 101, 1, 0, 64, false, t);
        b6_qp_zero_mtt = (sess.mptMttCacheStats(0).sram_evictions == 0
                          && warm.served_tier == QpContextTier::OnDieSram);
    }

    // --- Refusal controls R1..R10 ---
    const bool r1 = [&]() {
        QpLifecycleSession s;
        s.registerEndpoint(QpEndpointConfig{});
        s.allocatePd(0, 1);
        s.createQp(QpCreateConfig{}, 0);
        const bool bad1 = expectThrows([&]() {
            s.modifyQpToRtr(0, 101, QpRtrAttr{202, 0, "fe80::2", 2, 4096, 12, 4}, 0);
        });
        s.modifyQpToInit(0, 101, QpInitAttr{}, 0);
        const bool bad2 = expectThrows([&]() {
            s.modifyQpToRts(0, 101, QpRtsAttr{0, 14, 7, 6, 4}, 3000);
        });
        return bad1 && bad2;
    }();

    const bool r2 = [&]() {
        QpLifecycleSession s;
        s.registerEndpoint(QpEndpointConfig{});
        s.allocatePd(0, 1);
        s.registerMr(QpMemoryRegionConfig{}, 0);
        s.createQp(QpCreateConfig{}, 0);
        const bool recv_rst =
            expectThrows([&]() { s.validatePostRecv(0, 101, 1, 0); });
        s.modifyQpToInit(0, 101, QpInitAttr{}, 0);
        const bool send_init = expectThrows([&]() {
            s.validatePostSend(0, 101, 1, std::nullopt, std::nullopt, 3000);
        });
        return recv_rst && send_init;
    }();

    const bool r3 = [&]() {
        QpLifecycleSession s;
        s.registerEndpoint(QpEndpointConfig{});
        s.allocatePd(0, 1);
        s.allocatePd(0, 2);
        QpMemoryRegionConfig mr_pd2;
        mr_pd2.pd_id = 2;
        mr_pd2.mr_id = 2;
        mr_pd2.mkey = 0x2002;
        s.registerMr(mr_pd2, 0);
        QpMemoryRegionConfig mr_no_rw;
        mr_no_rw.pd_id = 1;
        mr_no_rw.mr_id = 1;
        mr_no_rw.mkey = 0x2001;
        mr_no_rw.access_flags = kQpAccessLocalWrite;
        s.registerMr(mr_no_rw, 0);
        s.createQp(QpCreateConfig{}, 0);
        s.modifyQpToInit(0, 101, QpInitAttr{}, 0);
        s.modifyQpToRtr(0, 101, QpRtrAttr{202, 0, "fe80::2", 2, 4096, 12, 4}, 3000);
        s.modifyQpToRts(0, 101, QpRtsAttr{0, 14, 7, 6, 4}, 6000);
        const bool cross_pd = expectThrows([&]() {
            s.validatePostSend(0, 101, 2, std::nullopt, std::nullopt, 9000);
        });
        const bool missing_flag = expectThrows([&]() {
            s.validatePostSend(
                0,
                101,
                1,
                kQpAccessRemoteWrite,
                std::make_pair(0U, 1ULL),
                9000);
        });
        return cross_pd && missing_flag;
    }();

    const bool r4 = [&]() {
        QpLifecycleSession s;
        s.registerEndpoint(QpEndpointConfig{});
        s.allocatePd(0, 1);
        s.registerMr(QpMemoryRegionConfig{}, 0);
        const bool with_mr = expectThrows([&]() { s.deallocatePd(0, 1); });
        s.deregisterMr(0, 1, 100);
        s.createQp(QpCreateConfig{}, 200);
        const bool with_qp = expectThrows([&]() { s.deallocatePd(0, 1); });
        return with_mr && with_qp;
    }();

    const bool r5 = [&]() {
        QpLifecycleSession s;
        s.registerEndpoint(QpEndpointConfig{});  // device_memory disabled
        s.allocatePd(0, 1);
        QpCreateConfig qp;
        qp.preferred_home_tier = QpContextTier::DeviceMemory;
        return expectThrows([&]() { s.createQp(qp, 0); });
    }();

    const bool r6 = [&]() {
        QpLifecycleSession s;
        QpEndpointConfig bad_roce;
        bad_roce.transport_family = QpTransportFamily::RoceV2;
        bad_roce.explicit_data_transport = QpDataTransportKind::IwarpTcpStream;
        QpEndpointConfig bad_ib;
        bad_ib.endpoint = 1;
        bad_ib.device_owner_id = 2;
        bad_ib.transport_family = QpTransportFamily::InfiniBand;
        bad_ib.explicit_data_transport = QpDataTransportKind::IwarpTcpStream;
        return expectThrows([&]() { s.registerEndpoint(bad_roce); })
            && expectThrows([&]() { s.registerEndpoint(bad_ib); });
    }();

    const bool r7 = [&]() {
        QpLifecycleSession s;
        s.registerEndpoint(QpEndpointConfig{});
        s.allocatePd(0, 1);
        s.createQp(QpCreateConfig{}, 0);
        s.modifyQpToInit(0, 101, QpInitAttr{}, 0);
        const bool bad_psn = expectThrows([&]() {
            s.modifyQpToRtr(
                0,
                101,
                QpRtrAttr{202, kQpMaxPsnExclusive, "fe80::2", 2, 4096, 12, 4},
                3000);
        });
        s.modifyQpToRtr(0, 101, QpRtrAttr{202, 0, "fe80::2", 2, 4096, 12, 4}, 3000);
        const bool bad_retry = expectThrows([&]() {
            s.modifyQpToRts(0, 101, QpRtsAttr{0, 14, 8, 6, 4}, 6000);
        });
        return bad_psn && bad_retry;
    }();

    const bool r8 = [&]() {
        QpLifecycleSession s;
        s.registerEndpoint(QpEndpointConfig{});
        s.allocatePd(0, 1);
        s.createQp(QpCreateConfig{}, 0);
        s.modifyQpToInit(0, 101, QpInitAttr{}, 0);
        const bool bad_mtu = expectThrows([&]() {
            s.modifyQpToRtr(0, 101, QpRtrAttr{202, 0, "fe80::2", 2, 1500, 12, 4}, 3000);
        });
        const bool zero_dqpn = expectThrows([&]() {
            s.modifyQpToRtr(0, 101, QpRtrAttr{0, 0, "fe80::2", 2, 4096, 12, 4}, 3000);
        });
        return bad_mtu && zero_dqpn;
    }();

    const bool r9 = [&]() {
        VirtualHostMemory vhm;
        HostMemoryAllocation bad_mkey;
        bad_mkey.allocation_id = 1;
        bad_mkey.device_owner_id = 1;
        bad_mkey.owner_kind = HostMemoryOwnerKind::QueuePair;
        bad_mkey.owner_id = 101;
        bad_mkey.object_kind = HostMemoryObjectKind::QpcIcm;
        bad_mkey.endpoint = PcieEndpointKind::HostPinnedMemory;
        bad_mkey.path_id = 2;
        bad_mkey.virtual_address = 0x100000;
        bad_mkey.length_bytes = 256;
        bad_mkey.pages.page_size_bytes = 4096;
        bad_mkey.pages.physical_page_addresses = {0x200000};
        bad_mkey.mkey = 77;

        HostMemoryAllocation bad_ep = bad_mkey;
        bad_ep.mkey = std::nullopt;
        bad_ep.endpoint = PcieEndpointKind::GpuMemory;
        return expectThrows([&]() { vhm.planRegistrations({bad_mkey}, 0); })
            && expectThrows([&]() { vhm.planRegistrations({bad_ep}, 0); });
    }();

    const bool r10 = [&]() {
        QpLifecycleSession s;
        QpEndpointConfig e0;
        e0.endpoint = 0;
        e0.device_owner_id = 1;
        e0.transport_family = QpTransportFamily::RoceV2;
        QpEndpointConfig e1;
        e1.endpoint = 1;
        e1.device_owner_id = 2;
        e1.gid = "fe80::2";
        e1.transport_family = QpTransportFamily::Iwarp;
        s.registerEndpoint(e0);
        s.registerEndpoint(e1);
        s.allocatePd(0, 1);
        s.allocatePd(1, 1);
        QpCreateConfig q0;
        q0.endpoint = 0;
        q0.pd_id = 1;
        q0.qpn = 101;
        QpCreateConfig q1;
        q1.endpoint = 1;
        q1.pd_id = 1;
        q1.qpn = 202;
        s.createQp(q0, 0);
        s.createQp(q1, 0);
        return expectThrows([&]() { s.pairEndpoints(QpPairingRequest{}); });
    }();

    std::ostringstream out;
    out << "{\n"
        << "  \"guards\": {\n"
        << "    \"G4_cx7_middle_device_memory_tier_disabled_by_default\": "
        << (g4_ok ? "true" : "false") << ",\n"
        << "    \"G5_qpc_fetch_never_takes_mkey_mpt_mtt_translation\": "
        << (g5_ok ? "true" : "false") << ",\n"
        << "    \"G6_tcp_role_roce_ib_control_only_vs_iwarp_data_transport\": "
        << (g6_ok ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"migrated_bookkeeping_v1\": "
        << e8_mig.preserved_bookkeeping_v1_json << ",\n"
        << "  \"exact_oracles\": {\n"
        << "    \"E1\": {\n"
        << "      \"destroyed_at_ps\": " << e1_destroy << ",\n"
        << "      \"err_at_ps\": " << e1_err << ",\n"
        << "      \"flush_error_count\": " << e1_flushed << ",\n"
        << "      \"init_at_ps\": " << e1_init << ",\n"
        << "      \"live_host_allocations_after_teardown\": " << e1_live_after
        << ",\n"
        << "      \"recv_allowed_in_init\": "
        << (e1_recv_init ? "true" : "false") << ",\n"
        << "      \"rtr_at_ps\": " << e1_rtr << ",\n"
        << "      \"rts_at_ps\": " << e1_rts << ",\n"
        << "      \"send_allowed_in_init\": "
        << (e1_send_init ? "true" : "false") << ",\n"
        << "      \"send_allowed_in_rts\": " << (e1_send_rts ? "true" : "false")
        << ",\n"
        << "      \"sqd_drained_at_ps\": " << e1_sqd_drained << ",\n"
        << "      \"sqd_draining_at_ps\": " << e1_sqd_draining << ",\n"
        << "      \"sqd_reenabled_rts_at_ps\": " << e1_sqd_rts << ",\n"
        << "      \"sqe_entered_at_ps\": " << e1_sqe << ",\n"
        << "      \"sqe_recovered_rts_at_ps\": " << e1_sqe_rts << "\n"
        << "    },\n"
        << "    \"E2\": {\n"
        << "      \"iwarp_rdma_cm\": {\n"
        << "        \"both_rts_at_ps\": " << *e2_iwarp_cm.both_rts_at_ps << ",\n"
        << "        \"data_transport\": \""
        << toString(e2_iwarp_cm.data_transport) << "\",\n"
        << "        \"tcp_carries_data_plane\": "
        << (e2_iwarp_cm.tcp_carries_data_plane ? "true" : "false") << "\n"
        << "      },\n"
        << "      \"roce_manual_oob_tcp\": {\n"
        << "        \"attr_exchanged_at_ps\": "
        << *e2_roce_tcp.attr_exchanged_at_ps << ",\n"
        << "        \"both_rts_at_ps\": " << *e2_roce_tcp.both_rts_at_ps << ",\n"
        << "        \"control_event_count\": "
        << e2_roce_tcp.control_event_count << ",\n"
        << "        \"data_transport\": \""
        << toString(e2_roce_tcp.data_transport) << "\",\n"
        << "        \"tcp_carries_data_plane\": "
        << (e2_roce_tcp.tcp_carries_data_plane ? "true" : "false") << ",\n"
        << "        \"tcp_connected_at_ps\": "
        << *e2_roce_tcp.tcp_connected_at_ps << "\n"
        << "      },\n"
        << "      \"roce_rdma_cm\": {\n"
        << "        \"both_rts_at_ps\": " << *e2_roce_cm.both_rts_at_ps << ",\n"
        << "        \"cm_event_sequence\": "
        << jsonStrVec(e2_roce_cm.cm_event_sequence) << ",\n"
        << "        \"data_transport\": \""
        << toString(e2_roce_cm.data_transport) << "\",\n"
        << "        \"initiator_rts_at_ps\": "
        << *e2_roce_cm.initiator_rts_at_ps << ",\n"
        << "        \"tcp_carries_data_plane\": "
        << (e2_roce_cm.tcp_carries_data_plane ? "true" : "false") << "\n"
        << "      }\n"
        << "    },\n"
        << "    \"E3\": {\n"
        << "      \"mismatch_rejection\": {\n"
        << "        \"ep0_final_state\": \"" << e3_ep0_st << "\",\n"
        << "        \"ep1_final_state\": \"" << e3_ep1_st << "\",\n"
        << "        \"reason\": \"" << e3_rej.failure_reason << "\",\n"
        << "        \"rejected_at_ps\": " << e3_rej.terminal_at_ps << ",\n"
        << "        \"status\": \"" << toString(e3_rej.status) << "\"\n"
        << "      },\n"
        << "      \"unresponsive_timeout\": {\n"
        << "        \"attempts_sent\": " << e3_to.attempts_sent << ",\n"
        << "        \"status\": \"" << toString(e3_to.status) << "\",\n"
        << "        \"timed_out_at_ps\": " << e3_to.terminal_at_ps << "\n"
        << "      }\n"
        << "    },\n"
        << "    \"E4\": {\n"
        << "      \"initial_live_allocations\": " << e4_init_live << ",\n"
        << "      \"initial_mpt_entries\": " << e4_init_mpt << ",\n"
        << "      \"initial_mtt_entries\": " << e4_init_mtt << ",\n"
        << "      \"post_mr1_dereg_live_allocations\": " << e4_mid_live << ",\n"
        << "      \"post_mr1_dereg_mpt_entries\": " << e4_mid_mpt << ",\n"
        << "      \"post_mr1_dereg_mtt_entries\": " << e4_mid_mtt << ",\n"
        << "      \"post_teardown_live_allocations\": " << e4_end_live << ",\n"
        << "      \"registration_events\": " << e4_reg_ev << ",\n"
        << "      \"teardown_events\": " << e4_td_ev << "\n"
        << "    },\n"
        << "    \"E5\": {\n"
        << "      \"cold_access_data_translation_stages\": "
        << jsonStrVec(e5_data_st) << ",\n"
        << "      \"cold_access_qpc_translation_stages\": "
        << jsonStrVec(e5_qpc_st) << ",\n"
        << "      \"cold_access_sq_ring_translation_stages\": "
        << jsonStrVec(e5_sq_st) << ",\n"
        << "      \"cross_domain_qp_churn_mpt_mtt_evictions\": " << e5_mtt_ev
        << ",\n"
        << "      \"cross_domain_qp_churn_qpc_evictions\": " << e5_qpc_ev
        << ",\n"
        << "      \"warm_access_extra_mtt_mpt_pcie_reads\": "
        << e5_warm_mtt_reads << ",\n"
        << "      \"warm_access_extra_qpc_icm_pcie_reads\": "
        << e5_warm_qpc_reads << ",\n"
        << "      \"warm_access_extra_wqe_pcie_reads\": " << e5_warm_wqe_reads
        << ",\n"
        << "      \"warm_qpc_hit_latency_ps\": " << e5_warm_qpc_ps << "\n"
        << "    },\n"
        << "    \"E6\": {\n"
        << "      \"cx7_default_device_memory_hits\": " << e6_cx7_dm_hits
        << ",\n"
        << "      \"cx7_default_reaccess_uses_host_icm\": "
        << (e6_cx7_re_host ? "true" : "false") << ",\n"
        << "      \"sram_hit_ps\": " << e6_sram_ps << ",\n"
        << "      \"three_tier_device_memory_hit_ps\": " << e6_dm_ps << ",\n"
        << "      \"three_tier_device_memory_hits\": " << e6_3t_dm_hits << ",\n"
        << "      \"three_tier_reaccess_host_icm_reads\": " << e6_3t_re_host
        << "\n"
        << "    },\n"
        << "    \"E7\": {\n"
        << "      \"all_both_rts_at_ps\": " << e7_rts_ps << ",\n"
        << "      \"policies\": [\"dcqcn\",\"rnic-nn\",\"rnic-cn\"],\n"
        << "      \"unique_hardware_qpc_hashes\": " << e7_hw_hashes.size()
        << ",\n"
        << "      \"unique_policy_tokens\": " << e7_tokens.size() << "\n"
        << "    },\n"
        << "    \"E8\": {\n"
        << "      \"migrated_qp_state\": \"" << toString(e8_mig.qp_state)
        << "\",\n"
        << "      \"migrated_wqe_count\": " << e8_mig.migrated_wqe_count << "\n"
        << "    }\n"
        << "  },\n"
        << "  \"behavioral\": {\n"
        << "    \"B1_post_warmup_misses_zero_at_or_below_capacity\": "
        << (b1_zero_le_cap ? "true" : "false") << ",\n"
        << "    \"B1_strict_miss_and_latency_increase_above_capacity\": "
        << (b1_inc_gt_cap ? "true" : "false") << ",\n"
        << "    \"B2_strict_mtt_mpt_pcie_reads_increasing\": "
        << (b2_stride_inc ? "true" : "false") << ",\n"
        << "    \"B3_strict_monotonic_both_mechanisms\": "
        << (b3_mono ? "true" : "false") << ",\n"
        << "    \"B3_manual_oob_tcp_faster_than_rdma_cm_at_each_rtt\": "
        << (b3_tcp_lt_cm ? "true" : "false") << ",\n"
        << "    \"B4_exact_linear_retry_timeout_scaling\": "
        << (b4_linear ? "true" : "false") << ",\n"
        << "    \"B5_strict_three_tier_ordering\": "
        << (b5_order ? "true" : "false") << ",\n"
        << "    \"B6_mr_churn_zero_qpc_evictions\": "
        << (b6_mr_zero_qpc ? "true" : "false") << ",\n"
        << "    \"B6_qp_churn_zero_mpt_mtt_evictions\": "
        << (b6_qp_zero_mtt ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"refusal_controls\": {\n"
        << "    \"R1_illegal_qp_state_transition_reset_to_rtr_or_init_to_rts_rejects\": "
        << (r1 ? "true" : "false") << ",\n"
        << "    \"R2_post_send_before_rts_or_post_recv_in_reset_rejects\": "
        << (r2 ? "true" : "false") << ",\n"
        << "    \"R3_cross_pd_mr_binding_or_missing_remote_access_flag_rejects\": "
        << (r3 ? "true" : "false") << ",\n"
        << "    \"R4_destroy_pd_with_live_qp_or_live_mr_rejects\": "
        << (r4 ? "true" : "false") << ",\n"
        << "    \"R5_device_memory_context_placement_when_middle_tier_disabled_rejects\": "
        << (r5 ? "true" : "false") << ",\n"
        << "    \"R6_tcp_data_transport_on_roce_or_infiniband_rejects\": "
        << (r6 ? "true" : "false") << ",\n"
        << "    \"R7_psn_exceeding_24_bits_or_retry_count_above_7_rejects\": "
        << (r7 ? "true" : "false") << ",\n"
        << "    \"R8_invalid_path_mtu_or_zero_destination_qpn_in_rtr_rejects\": "
        << (r8 ? "true" : "false") << ",\n"
        << "    \"R9_qpc_allocation_with_mkey_or_non_host_pinned_icm_rejects\": "
        << (r9 ? "true" : "false") << ",\n"
        << "    \"R10_pairing_incompatible_transport_families_roce_vs_iwarp_rejects\": "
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
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 >= argc) {
                throw std::invalid_argument("missing option value");
            }
            if (std::string(argv[i]) == "--json-out") {
                json_out = argv[i + 1];
            } else {
                throw std::invalid_argument(
                    std::string("unknown option: ") + argv[i]);
            }
        }
        if (!json_out.has_value()) {
            throw std::invalid_argument("requires --json-out <path>");
        }
        return runProbe(*json_out);
    } catch (const std::exception& err) {
        std::cerr << "simllm_rnic_qp_lifecycle_probe: " << err.what() << '\n';
        return 2;
    }
}
