#include "simllm/rnic/qp_lifecycle.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace simllm::rnic;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_failures;
        std::cerr << "FAIL: " << msg << '\n';
    }
}

template <typename Fn>
void checkThrows(Fn&& fn, const std::string& msg) {
    try {
        fn();
        check(false, msg);
    } catch (const std::exception&) {
        check(true, msg);
    }
}

}  // namespace

int main() {
    // 1. State machine, PD/MR ownership, and QPC 0-MKey/MTT rule.
    {
        QpLifecycleSession sess;
        QpEndpointConfig ep0;
        ep0.endpoint = 0;
        ep0.device_owner_id = 1;
        ep0.gid = "fe80::1";
        sess.registerEndpoint(ep0);
        sess.allocatePd(0, 1);

        QpMemoryRegionConfig mr;
        mr.endpoint = 0;
        mr.pd_id = 1;
        mr.mr_id = 10;
        mr.mkey = 0x1010;
        mr.length_bytes = 16384;
        sess.registerMr(mr, 0);

        QpCreateConfig qp;
        qp.endpoint = 0;
        qp.pd_id = 1;
        qp.qpn = 101;
        sess.createQp(qp, 0);

        check(sess.hostMemory().liveAllocationCount() == 4, "3 QP + 1 MR allocs");
        check(sess.totalMptEntries(0) == 1, "1 MPT");
        check(sess.totalMttEntries(0) == 4, "4 MTTs");

        checkThrows(
            [&]() { sess.validatePostRecv(0, 101, 10, 0); },
            "postRecv rejected in RESET");
        checkThrows(
            [&]() {
                sess.modifyQpToRtr(0, 101, QpRtrAttr{202, 0, "fe80::2", 2, 4096, 12, 4}, 0);
            },
            "RESET -> RTR rejected");

        const auto t_init = sess.modifyQpToInit(0, 101, QpInitAttr{}, 1000);
        check(t_init == 3000, "INIT at 3000");
        sess.validatePostRecv(0, 101, 10, 3000);
        checkThrows(
            [&]() {
                sess.validatePostSend(0, 101, 10, std::nullopt, std::nullopt, 3000);
            },
            "postSend rejected in INIT");

        const auto t_rtr = sess.modifyQpToRtr(
            0, 101, QpRtrAttr{202, 500, "fe80::2", 2, 4096, 12, 4}, 3000);
        check(t_rtr == 5000, "RTR at 5000");
        const auto t_rts =
            sess.modifyQpToRts(0, 101, QpRtsAttr{600, 14, 7, 6, 4}, 5000);
        check(t_rts == 7000, "RTS at 7000");

        const auto qpc_cold = sess.accessQpc(0, 101, 7000);
        check(
            qpc_cold.served_tier == QpContextTier::HostPinnedMemory
                && qpc_cold.translation_stages.empty(),
            "cold QPC ICM has 0 translation stages");
        const auto qpc_warm = sess.accessQpc(0, 101, 9000);
        check(
            qpc_warm.served_tier == QpContextTier::OnDieSram
                && qpc_warm.latency_ps == 20,
            "warm QPC SRAM hit at 20 ps");

        const auto mr_cold = sess.accessMrData(0, 101, 10, 0, 64, false, 10000);
        check(
            mr_cold.translation_stages.size() == 3,
            "cold MR data access takes [Mkey, Mpt, Mtt]");

        sess.teardownQp(0, 101, 20000);
        sess.deregisterMr(0, 10, 22000);
        sess.deallocatePd(0, 1);
        check(sess.hostMemory().liveAllocationCount() == 0, "0 live allocations");
        sess.validateInvariants();
    }

    // 2. Manual OOB TCP vs RDMA_CM pairing and iWARP TCP transport rule.
    {
        for (QpTransportFamily fam :
             {QpTransportFamily::RoceV2, QpTransportFamily::Iwarp}) {
            QpLifecycleSession sess;
            QpEndpointConfig e0;
            e0.endpoint = 0;
            e0.device_owner_id = 1;
            e0.transport_family = fam;
            e0.gid = "fe80::10";
            QpEndpointConfig e1 = e0;
            e1.endpoint = 1;
            e1.device_owner_id = 2;
            e1.gid = "fe80::20";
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
            const auto out = sess.pairEndpoints(req);
            check(
                out.status == QpPairingStatus::Established
                    && out.both_rts_at_ps == std::optional<Picoseconds>(37000),
                "RDMA_CM established at 37000 ps");
            check(
                out.tcp_carries_data_plane == (fam == QpTransportFamily::Iwarp),
                "TCP data-plane role matches transport family");
            sess.validateInvariants();
        }
    }

    return g_failures == 0 ? 0 : 1;
}
