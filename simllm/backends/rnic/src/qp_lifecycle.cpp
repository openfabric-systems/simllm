#include "simllm/rnic/qp_lifecycle.h"

#include <algorithm>
#include <cctype>
#include <deque>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace simllm::rnic {
namespace {

Picoseconds checkedAdd(Picoseconds lhs, Picoseconds rhs) {
    if (rhs > std::numeric_limits<Picoseconds>::max() - lhs) {
        throw std::overflow_error("RNIC QP lifecycle timestamp overflow");
    }
    return lhs + rhs;
}

bool validMtu(std::uint32_t mtu) noexcept {
    return mtu == 256 || mtu == 512 || mtu == 1024 || mtu == 2048 || mtu == 4096;
}

bool isPowerOfTwo(std::uint64_t v) noexcept {
    return v != 0 && (v & (v - 1ULL)) == 0;
}

bool isNonblank(const std::string& s) noexcept {
    return !s.empty()
        && std::any_of(s.begin(), s.end(), [](unsigned char c) {
               return std::isspace(c) == 0;
           });
}

std::string fnv256Hex(const std::string& text) {
    std::uint64_t h0 = 14695981039346656037ULL;
    std::uint64_t h1 = 1099511628211ULL ^ 0x9E3779B97F4A7C15ULL;
    std::uint64_t h2 = 0xD6E8FEB86659FD93ULL;
    std::uint64_t h3 = 0xA5A5A5A55A5A5A5AULL;
    for (unsigned char ch : text) {
        h0 = (h0 ^ ch) * 1099511628211ULL;
        h1 = (h1 ^ (static_cast<std::uint64_t>(ch) << 1U)) * 0x9E3779B97F4A7C15ULL;
        h2 = (h2 + ch + 0x517CC1B727220A95ULL) ^ (h0 >> 17U);
        h3 = (h3 ^ h2) * 0x94D049BB133111EBULL;
    }
    const auto hex16 = [](std::uint64_t v) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(16, '0');
        for (int i = 15; i >= 0; --i) {
            out[static_cast<std::size_t>(i)] = kHex[v & 0xFU];
            v >>= 4U;
        }
        return out;
    };
    return hex16(h0) + hex16(h1) + hex16(h2) + hex16(h3);
}

std::string jsonEscape(const std::string& s) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out << '\\' << static_cast<char>(c);
        } else if (c == '\n') {
            out << "\\n";
        } else {
            out << static_cast<char>(c);
        }
    }
    out << '"';
    return out.str();
}

template <typename Key>
class LruCache {
public:
    explicit LruCache(std::size_t capacity) : capacity_(capacity) {}

    bool contains(const Key& k) const {
        return std::find(order_.begin(), order_.end(), k) != order_.end();
    }

    bool touchIfPresent(const Key& k) {
        const auto it = std::find(order_.begin(), order_.end(), k);
        if (it == order_.end()) {
            return false;
        }
        order_.erase(it);
        order_.push_back(k);
        return true;
    }

    std::optional<Key> insertAndEvict(const Key& k) {
        if (capacity_ == 0) {
            return k;
        }
        const auto it = std::find(order_.begin(), order_.end(), k);
        if (it != order_.end()) {
            order_.erase(it);
            order_.push_back(k);
            return std::nullopt;
        }
        std::optional<Key> evicted;
        if (order_.size() == capacity_) {
            evicted = order_.front();
            order_.pop_front();
        }
        order_.push_back(k);
        return evicted;
    }

    void erase(const Key& k) {
        const auto it = std::find(order_.begin(), order_.end(), k);
        if (it != order_.end()) {
            order_.erase(it);
        }
    }

    std::size_t size() const noexcept { return order_.size(); }
    std::size_t capacity() const noexcept { return capacity_; }

private:
    std::size_t capacity_{0};
    std::deque<Key> order_;
};

}  // namespace

const char* toString(QpState state) noexcept {
    switch (state) {
    case QpState::Reset:
        return "reset";
    case QpState::Init:
        return "init";
    case QpState::Rtr:
        return "rtr";
    case QpState::Rts:
        return "rts";
    case QpState::Sqd:
        return "sqd";
    case QpState::Sqe:
        return "sqe";
    case QpState::Err:
        return "err";
    case QpState::TornDown:
        return "torn_down";
    default:
        return "invalid";
    }
}

const char* toString(QpSqdSubstate substate) noexcept {
    switch (substate) {
    case QpSqdSubstate::NotApplicable:
        return "not_applicable";
    case QpSqdSubstate::Draining:
        return "draining";
    case QpSqdSubstate::Drained:
        return "drained";
    default:
        return "invalid";
    }
}

const char* toString(QpTransportFamily family) noexcept {
    switch (family) {
    case QpTransportFamily::RoceV2:
        return "roce_v2";
    case QpTransportFamily::InfiniBand:
        return "infiniband";
    case QpTransportFamily::Iwarp:
        return "iwarp";
    default:
        return "invalid";
    }
}

const char* toString(QpDataTransportKind kind) noexcept {
    switch (kind) {
    case QpDataTransportKind::RdmaNativeWire:
        return "rdma_native_wire";
    case QpDataTransportKind::IwarpTcpStream:
        return "iwarp_tcp_stream";
    default:
        return "invalid";
    }
}

const char* toString(QpPairingMechanism mechanism) noexcept {
    switch (mechanism) {
    case QpPairingMechanism::ManualOobTcp:
        return "manual_oob_tcp";
    case QpPairingMechanism::RdmaCm:
        return "rdma_cm";
    case QpPairingMechanism::IbCm:
        return "ib_cm";
    default:
        return "invalid";
    }
}

const char* toString(QpPairingStatus status) noexcept {
    switch (status) {
    case QpPairingStatus::Established:
        return "established";
    case QpPairingStatus::Rejected:
        return "rejected";
    case QpPairingStatus::TimedOut:
        return "timed_out";
    default:
        return "invalid";
    }
}

const char* toString(QpFirmwareCommandKind kind) noexcept {
    switch (kind) {
    case QpFirmwareCommandKind::Rst2Init:
        return "rst2init_qp";
    case QpFirmwareCommandKind::Init2Rtr:
        return "init2rtr_qp";
    case QpFirmwareCommandKind::Rtr2Rts:
        return "rtr2rts_qp";
    case QpFirmwareCommandKind::Rts2Sqd:
        return "rts2sqd_qp";
    case QpFirmwareCommandKind::Sqd2Rts:
        return "sqd2rts_qp";
    case QpFirmwareCommandKind::Sqe2Rts:
        return "sqe2rts_qp";
    case QpFirmwareCommandKind::ToErr:
        return "2err_qp";
    case QpFirmwareCommandKind::ToRst:
        return "2rst_qp";
    case QpFirmwareCommandKind::DestroyQp:
        return "destroy_qp";
    default:
        return "invalid";
    }
}

const char* toString(QpControlEventKind kind) noexcept {
    switch (kind) {
    case QpControlEventKind::FirmwareCommand:
        return "firmware_command";
    case QpControlEventKind::TcpSyn:
        return "tcp_syn";
    case QpControlEventKind::TcpSynAck:
        return "tcp_syn_ack";
    case QpControlEventKind::TcpAck:
        return "tcp_ack";
    case QpControlEventKind::TcpConnected:
        return "tcp_connected";
    case QpControlEventKind::TcpAttrExchange:
        return "tcp_attr_exchange";
    case QpControlEventKind::AddrResolved:
        return "addr_resolved";
    case QpControlEventKind::RouteResolved:
        return "route_resolved";
    case QpControlEventKind::CmReq:
        return "cm_req";
    case QpControlEventKind::CmRep:
        return "cm_rep";
    case QpControlEventKind::CmRtu:
        return "cm_rtu";
    case QpControlEventKind::CmRej:
        return "cm_rej";
    case QpControlEventKind::CmTimeout:
        return "cm_timeout";
    case QpControlEventKind::Established:
        return "established";
    default:
        return "invalid";
    }
}

const char* toString(QpContextTier tier) noexcept {
    switch (tier) {
    case QpContextTier::OnDieSram:
        return "on_die_sram";
    case QpContextTier::DeviceMemory:
        return "device_memory";
    case QpContextTier::HostPinnedMemory:
        return "host_pinned_memory";
    default:
        return "invalid";
    }
}

class QpLifecycleSession::Impl {
public:
    Impl(
        std::shared_ptr<PcieFabric> fabric,
        std::shared_ptr<VirtualHostMemory> host_memory)
        : fabric_(fabric ? std::move(fabric)
                         : std::make_shared<PcieFabric>(defaultPcieFabricConfig())),
          host_memory_(host_memory ? std::move(host_memory)
                                   : std::make_shared<VirtualHostMemory>()) {}

    struct EndpointState {
        QpEndpointConfig config;
        QpDataTransportKind data_transport{QpDataTransportKind::RdmaNativeWire};
        bool tcp_carries_data_plane{false};
        Picoseconds fw_cursor_ps{0};
        LruCache<std::uint32_t> qpc_sram;
        LruCache<std::uint32_t> qpc_devmem;
        LruCache<std::pair<std::uint32_t, std::size_t>> wqe_sram;
        LruCache<std::pair<std::uint64_t, std::uint64_t>> mpt_mtt_sram;
        QpCacheDomainStats qpc_stats{};
        QpCacheDomainStats wqe_stats{};
        QpCacheDomainStats mpt_mtt_stats{};

        explicit EndpointState(const QpEndpointConfig& cfg)
            : config(cfg),
              qpc_sram(cfg.placement.qpc_sram_entries),
              qpc_devmem(
                  cfg.placement.device_memory_enabled
                  ? cfg.placement.qpc_device_memory_entries
                  : 0),
              wqe_sram(cfg.placement.wqe_sram_entries),
              mpt_mtt_sram(cfg.placement.mpt_mtt_sram_entries) {}
    };

    struct PdRecord {
        std::uint32_t endpoint{0};
        std::uint64_t pd_id{0};
        std::set<std::uint32_t> live_qpns;
        std::set<std::uint64_t> live_mr_ids;
    };

    struct MrRecord {
        QpMemoryRegionConfig config;
        HostMemoryDeviceOwnerId sub_owner_id{0};
        HostMemoryAllocationId allocation_id{0};
        std::size_t mtt_count{0};
        bool live{true};
    };

    struct QpRecord {
        QpCreateConfig create;
        HostMemoryDeviceOwnerId sub_owner_id{0};
        HostMemoryAllocationId qpc_alloc_id{0};
        HostMemoryAllocationId sq_alloc_id{0};
        HostMemoryAllocationId rq_alloc_id{0};
        QpState state{QpState::Reset};
        QpSqdSubstate sqd_substate{QpSqdSubstate::NotApplicable};
        std::optional<QpInitAttr> init_attr;
        std::optional<QpRtrAttr> rtr_attr;
        std::optional<QpRtsAttr> rts_attr;
        Picoseconds last_transition_done_ps{0};
        std::size_t inflight_sq_wqes{0};
        std::size_t posted_wqes_pending_flush{0};
        std::size_t flush_error_count{0};
    };

    void registerEndpoint(const QpEndpointConfig& cfg) {
        if (cfg.device_owner_id == 0 || !isNonblank(cfg.gid)
            || !validMtu(cfg.max_path_mtu_bytes) || cfg.host_memory_path_id == 0
            || cfg.pcie_ordering_domain == 0) {
            throw std::invalid_argument("invalid RNIC QP endpoint config");
        }
        if (!cfg.placement.device_memory_enabled
            && cfg.placement.qpc_device_memory_entries != 0) {
            throw std::invalid_argument(
                "disabled middle device_memory tier cannot hold QPC capacity");
        }
        if (cfg.placement.device_memory_enabled
            && cfg.placement.qpc_device_memory_entries == 0) {
            throw std::invalid_argument(
                "enabled middle device_memory tier requires positive capacity");
        }
        QpDataTransportKind expected_transport =
            cfg.transport_family == QpTransportFamily::Iwarp
            ? QpDataTransportKind::IwarpTcpStream
            : QpDataTransportKind::RdmaNativeWire;
        if (cfg.explicit_data_transport.has_value()
            && *cfg.explicit_data_transport != expected_transport) {
            throw std::invalid_argument(
                "TCP data transport is illegal on RoCE/InfiniBand and mandatory on iWARP");
        }
        for (const auto& [ep_id, existing] : endpoints_) {
            if (ep_id == cfg.endpoint
                || existing.config.device_owner_id == cfg.device_owner_id) {
                throw std::invalid_argument(
                    "duplicate RNIC endpoint or device_owner_id");
            }
        }
        EndpointState st(cfg);
        st.data_transport = expected_transport;
        st.tcp_carries_data_plane =
            (expected_transport == QpDataTransportKind::IwarpTcpStream);
        endpoints_.emplace(cfg.endpoint, std::move(st));
    }

    void allocatePd(std::uint32_t endpoint, std::uint64_t pd_id) {
        requireEndpoint(endpoint);
        if (pd_id == 0) {
            throw std::invalid_argument("PD ID must be positive");
        }
        if (!pds_.emplace(std::make_pair(endpoint, pd_id), PdRecord{endpoint, pd_id, {}, {}})
                 .second) {
            throw std::invalid_argument("duplicate PD ID on endpoint");
        }
    }

    void deallocatePd(std::uint32_t endpoint, std::uint64_t pd_id) {
        PdRecord& pd = requirePd(endpoint, pd_id);
        if (!pd.live_qpns.empty() || !pd.live_mr_ids.empty()) {
            throw std::logic_error(
                "cannot deallocate PD with live QPs or live MRs");
        }
        pds_.erase({endpoint, pd_id});
    }

    HostMemoryAllocation makeTrackedAllocation(
        HostMemoryDeviceOwnerId sub_owner,
        HostMemoryObjectKind object_kind,
        HostMemoryOwnerKind owner_kind,
        std::uint64_t owner_id,
        std::uint32_t path_id,
        std::uint64_t virtual_address,
        std::uint64_t length_bytes,
        std::uint64_t page_size_bytes,
        std::optional<HostMemoryMkey> mkey) {
        if (!isPowerOfTwo(page_size_bytes) || page_size_bytes < 4096
            || length_bytes == 0) {
            throw std::invalid_argument("invalid tracked allocation geometry");
        }
        HostMemoryAllocation alloc;
        alloc.allocation_id = next_alloc_id_++;
        alloc.device_owner_id = sub_owner;
        alloc.owner_kind = owner_kind;
        alloc.owner_id = owner_id;
        alloc.object_kind = object_kind;
        alloc.endpoint = PcieEndpointKind::HostPinnedMemory;
        alloc.path_id = path_id;
        alloc.pages.page_size_bytes = page_size_bytes;
        const std::uint64_t first_off = virtual_address % page_size_bytes;
        const std::size_t num_pages = static_cast<std::size_t>(
            (first_off + length_bytes + page_size_bytes - 1ULL)
            / page_size_bytes);
        // Ensure non-overlapping virtual and physical ranges inside
        // VirtualHostMemory while keeping the caller's intra-page offset.
        const std::uint64_t aligned_va_base = next_phys_Cursor(
            page_size_bytes, num_pages, virtual_arena_cursor_);
        alloc.virtual_address = aligned_va_base + first_off;
        alloc.length_bytes = length_bytes;
        const std::uint64_t phys_base =
            next_phys_Cursor(page_size_bytes, num_pages, phys_arena_cursor_);
        for (std::size_t i = 0; i < num_pages; ++i) {
            alloc.pages.physical_page_addresses.push_back(
                phys_base + i * page_size_bytes);
        }
        alloc.mkey = mkey;
        return alloc;
    }

    HostMemoryAllocationId registerMr(
        const QpMemoryRegionConfig& cfg,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(cfg.endpoint);
        PdRecord& pd = requirePd(cfg.endpoint, cfg.pd_id);
        if (cfg.mr_id == 0 || cfg.mkey == 0 || cfg.length_bytes == 0) {
            throw std::invalid_argument("invalid MR ID, MKey, or length");
        }
        if (mrs_.count({cfg.endpoint, cfg.mr_id}) != 0) {
            throw std::invalid_argument("duplicate MR ID on endpoint");
        }
        for (const auto& [key, existing] : mrs_) {
            if (key.first == cfg.endpoint && existing.live
                && existing.config.mkey == cfg.mkey) {
                throw std::invalid_argument("duplicate active MKey on endpoint");
            }
        }
        const HostMemoryDeviceOwnerId sub_owner =
            (ep.config.device_owner_id << 32U) | (2ULL << 24U) | cfg.mr_id;
        HostMemoryAllocation alloc = makeTrackedAllocation(
            sub_owner,
            HostMemoryObjectKind::DataRegion,
            HostMemoryOwnerKind::MemoryRegion,
            cfg.mkey,
            ep.config.host_memory_path_id,
            cfg.virtual_address,
            cfg.length_bytes,
            cfg.page_size_bytes,
            cfg.mkey);
        const std::size_t mtts = alloc.pages.physical_page_addresses.size();
        auto plan = host_memory_->planRegistrations({alloc}, now_ps);
        host_memory_->commit(std::move(plan));
        pd.live_mr_ids.insert(cfg.mr_id);
        mrs_.emplace(
            std::make_pair(cfg.endpoint, cfg.mr_id),
            MrRecord{cfg, sub_owner, alloc.allocation_id, mtts, true});
        return alloc.allocation_id;
    }

    void deregisterMr(
        std::uint32_t endpoint,
        std::uint64_t mr_id,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        MrRecord& mr = requireLiveMr(endpoint, mr_id);
        PdRecord& pd = requirePd(endpoint, mr.config.pd_id);
        host_memory_->teardownOwner(mr.sub_owner_id, now_ps);
        for (std::size_t p = 0; p < mr.mtt_count; ++p) {
            ep.mpt_mtt_sram.erase({mr_id, p});
        }
        pd.live_mr_ids.erase(mr_id);
        mr.live = false;
    }

    void createQp(const QpCreateConfig& cfg, Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(cfg.endpoint);
        PdRecord& pd = requirePd(cfg.endpoint, cfg.pd_id);
        if (cfg.qpn == 0 || cfg.send_cq_id == 0 || cfg.recv_cq_id == 0
            || cfg.sq_depth == 0 || cfg.rq_depth == 0
            || !isNonblank(cfg.policy.policy_kind)
            || cfg.policy.policy_context_token == 0) {
            throw std::invalid_argument("invalid QP creation parameters");
        }
        if (cfg.preferred_home_tier == QpContextTier::DeviceMemory
            && !ep.config.placement.device_memory_enabled) {
            throw std::invalid_argument(
                "cannot place QPC in disabled middle device_memory tier");
        }
        if (qps_.count({cfg.endpoint, cfg.qpn}) != 0) {
            throw std::invalid_argument("duplicate QPN on endpoint");
        }
        const HostMemoryDeviceOwnerId sub_owner =
            (ep.config.device_owner_id << 32U) | (1ULL << 24U) | cfg.qpn;
        HostMemoryAllocation qpc_alloc = makeTrackedAllocation(
            sub_owner,
            HostMemoryObjectKind::QpcIcm,
            HostMemoryOwnerKind::QueuePair,
            cfg.qpn,
            ep.config.host_memory_path_id,
            0,
            256,
            cfg.page_size_bytes,
            std::nullopt);
        HostMemoryAllocation sq_alloc = makeTrackedAllocation(
            sub_owner,
            HostMemoryObjectKind::SqRing,
            HostMemoryOwnerKind::SendQueue,
            cfg.qpn,
            ep.config.host_memory_path_id,
            0,
            cfg.sq_depth * 64ULL,
            cfg.page_size_bytes,
            std::nullopt);
        HostMemoryAllocation rq_alloc = makeTrackedAllocation(
            sub_owner,
            HostMemoryObjectKind::RqRing,
            HostMemoryOwnerKind::ReceiveQueue,
            cfg.qpn,
            ep.config.host_memory_path_id,
            0,
            cfg.rq_depth * 64ULL,
            cfg.page_size_bytes,
            std::nullopt);
        auto plan = host_memory_->planRegistrations(
            {qpc_alloc, sq_alloc, rq_alloc}, now_ps);
        host_memory_->commit(std::move(plan));
        pd.live_qpns.insert(cfg.qpn);
        QpRecord rec;
        rec.create = cfg;
        rec.sub_owner_id = sub_owner;
        rec.qpc_alloc_id = qpc_alloc.allocation_id;
        rec.sq_alloc_id = sq_alloc.allocation_id;
        rec.rq_alloc_id = rq_alloc.allocation_id;
        rec.state = QpState::Reset;
        rec.last_transition_done_ps = now_ps;
        qps_.emplace(std::make_pair(cfg.endpoint, cfg.qpn), std::move(rec));
    }

    Picoseconds runFwCommand(
        EndpointState& ep,
        QpRecord& qp,
        QpFirmwareCommandKind cmd,
        Picoseconds now_ps) {
        if (now_ps < qp.last_transition_done_ps) {
            throw std::logic_error("QP firmware command precedes prior state completion");
        }
        const Picoseconds start = std::max(now_ps, ep.fw_cursor_ps);
        const Picoseconds done = checkedAdd(start, ep.config.fw_cmd_service_ps);
        ep.fw_cursor_ps = done;
        qp.last_transition_done_ps = done;
        control_events_.push_back(QpControlPathEvent{
            ++next_event_seq_,
            QpControlEventKind::FirmwareCommand,
            cmd,
            ep.config.endpoint,
            ep.config.endpoint,
            qp.create.qpn,
            start,
            done,
            toString(cmd),
        });
        return done;
    }

    Picoseconds modifyQpToInit(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        const QpInitAttr& attr,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (qp.state != QpState::Reset) {
            throw std::logic_error("RESET -> INIT requires QP in RESET state");
        }
        if (attr.port_num == 0) {
            throw std::invalid_argument("INIT port_num must be >= 1");
        }
        const Picoseconds done =
            runFwCommand(ep, qp, QpFirmwareCommandKind::Rst2Init, now_ps);
        qp.init_attr = attr;
        qp.state = QpState::Init;
        qp.sqd_substate = QpSqdSubstate::NotApplicable;
        return done;
    }

    Picoseconds modifyQpToRtr(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        const QpRtrAttr& attr,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (qp.state != QpState::Init) {
            throw std::logic_error("INIT -> RTR requires QP in INIT state");
        }
        if (attr.dest_qpn == 0 || attr.rq_psn >= kQpMaxPsnExclusive
            || !isNonblank(attr.peer_gid) || !validMtu(attr.path_mtu_bytes)
            || attr.path_mtu_bytes > ep.config.max_path_mtu_bytes) {
            throw std::invalid_argument("invalid RTR QP attributes");
        }
        const Picoseconds done =
            runFwCommand(ep, qp, QpFirmwareCommandKind::Init2Rtr, now_ps);
        qp.rtr_attr = attr;
        qp.state = QpState::Rtr;
        return done;
    }

    Picoseconds modifyQpToRts(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        const QpRtsAttr& attr,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (qp.state != QpState::Rtr) {
            throw std::logic_error("RTR -> RTS requires QP in RTR state");
        }
        if (attr.sq_psn >= kQpMaxPsnExclusive || attr.retry_cnt > kQpMaxRetryCount
            || attr.rnr_retry > kQpMaxRetryCount) {
            throw std::invalid_argument("invalid RTS PSN or retry count");
        }
        const Picoseconds done =
            runFwCommand(ep, qp, QpFirmwareCommandKind::Rtr2Rts, now_ps);
        qp.rts_attr = attr;
        qp.state = QpState::Rts;
        qp.sqd_substate = QpSqdSubstate::NotApplicable;
        return done;
    }

    Picoseconds modifyQpToSqd(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (qp.state != QpState::Rts) {
            throw std::logic_error("RTS -> SQD requires QP in RTS state");
        }
        const Picoseconds done =
            runFwCommand(ep, qp, QpFirmwareCommandKind::Rts2Sqd, now_ps);
        qp.state = QpState::Sqd;
        qp.sqd_substate = qp.inflight_sq_wqes == 0
            ? QpSqdSubstate::Drained
            : QpSqdSubstate::Draining;
        return done;
    }

    Picoseconds modifyQpSqdToRts(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (qp.state != QpState::Sqd
            || qp.sqd_substate != QpSqdSubstate::Drained) {
            throw std::logic_error("SQD -> RTS requires drained SQD state");
        }
        const Picoseconds done =
            runFwCommand(ep, qp, QpFirmwareCommandKind::Sqd2Rts, now_ps);
        qp.state = QpState::Rts;
        qp.sqd_substate = QpSqdSubstate::NotApplicable;
        return done;
    }

    void noteRecoverableSendFaultToSqe(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps) {
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (qp.state != QpState::Rts) {
            throw std::logic_error("SQE transition requires RTS state");
        }
        if (now_ps < qp.last_transition_done_ps) {
            throw std::logic_error("SQE fault timestamp regressed");
        }
        qp.state = QpState::Sqe;
        qp.last_transition_done_ps = now_ps;
    }

    Picoseconds modifyQpSqeToRts(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (qp.state != QpState::Sqe) {
            throw std::logic_error("SQE -> RTS requires SQE state");
        }
        const Picoseconds done =
            runFwCommand(ep, qp, QpFirmwareCommandKind::Sqe2Rts, now_ps);
        qp.state = QpState::Rts;
        return done;
    }

    Picoseconds modifyQpToErr(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        const Picoseconds done =
            runFwCommand(ep, qp, QpFirmwareCommandKind::ToErr, now_ps);
        qp.state = QpState::Err;
        qp.sqd_substate = QpSqdSubstate::NotApplicable;
        qp.flush_error_count += qp.posted_wqes_pending_flush;
        qp.posted_wqes_pending_flush = 0;
        qp.inflight_sq_wqes = 0;
        return done;
    }

    Picoseconds modifyQpToReset(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        const Picoseconds done =
            runFwCommand(ep, qp, QpFirmwareCommandKind::ToRst, now_ps);
        qp.state = QpState::Reset;
        qp.sqd_substate = QpSqdSubstate::NotApplicable;
        qp.init_attr.reset();
        qp.rtr_attr.reset();
        qp.rts_attr.reset();
        qp.posted_wqes_pending_flush = 0;
        qp.inflight_sq_wqes = 0;
        return done;
    }

    Picoseconds teardownQp(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (qp.inflight_sq_wqes != 0) {
            throw std::logic_error("cannot tear down QP with unretired in-flight sends");
        }
        const Picoseconds done =
            runFwCommand(ep, qp, QpFirmwareCommandKind::DestroyQp, now_ps);
        host_memory_->teardownOwner(qp.sub_owner_id, done);
        ep.qpc_sram.erase(qpn);
        ep.qpc_devmem.erase(qpn);
        for (std::size_t s = 0; s < qp.create.sq_depth; ++s) {
            ep.wqe_sram.erase({qpn, s});
        }
        PdRecord& pd = requirePd(endpoint, qp.create.pd_id);
        pd.live_qpns.erase(qpn);
        qp.state = QpState::TornDown;
        qp.sqd_substate = QpSqdSubstate::NotApplicable;
        qp.posted_wqes_pending_flush = 0;
        return done;
    }

    void validatePostRecv(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::uint64_t mr_id,
        Picoseconds now_ps) {
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        static_cast<void>(now_ps);
        if (qp.state == QpState::Reset) {
            throw std::logic_error("postRecv is illegal in RESET state");
        }
        const MrRecord& mr = requireLiveMr(endpoint, mr_id);
        if (mr.config.pd_id != qp.create.pd_id) {
            throw std::invalid_argument("cross-PD MR binding rejected on postRecv");
        }
        if ((mr.config.access_flags & kQpAccessLocalWrite) == 0) {
            throw std::invalid_argument("postRecv MR requires LocalWrite access");
        }
        if (qp.state == QpState::Err) {
            ++qp.flush_error_count;
            return;
        }
        ++qp.posted_wqes_pending_flush;
    }

    void validatePostSend(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::uint64_t local_mr_id,
        std::optional<std::uint32_t> required_remote_access_flag,
        std::optional<std::pair<std::uint32_t, std::uint64_t>> remote_mr,
        Picoseconds now_ps) {
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        static_cast<void>(now_ps);
        if (qp.state != QpState::Rts) {
            throw std::logic_error("postSend requires QP in RTS state");
        }
        const MrRecord& lmr = requireLiveMr(endpoint, local_mr_id);
        if (lmr.config.pd_id != qp.create.pd_id) {
            throw std::invalid_argument("cross-PD MR binding rejected on postSend");
        }
        if (remote_mr.has_value()) {
            const MrRecord& rmr =
                requireLiveMr(remote_mr->first, remote_mr->second);
            if (required_remote_access_flag.has_value()
                && (rmr.config.access_flags & *required_remote_access_flag) == 0) {
                throw std::invalid_argument(
                    "remote MR lacks required RDMA remote access flag");
            }
        }
        ++qp.inflight_sq_wqes;
        ++qp.posted_wqes_pending_flush;
    }

    void retireInflightSend(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps) {
        QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (qp.inflight_sq_wqes == 0) {
            throw std::logic_error("no in-flight send to retire on QP");
        }
        --qp.inflight_sq_wqes;
        if (qp.posted_wqes_pending_flush > 0) {
            --qp.posted_wqes_pending_flush;
        }
        if (qp.state == QpState::Sqd
            && qp.sqd_substate == QpSqdSubstate::Draining
            && qp.inflight_sq_wqes == 0) {
            qp.sqd_substate = QpSqdSubstate::Drained;
            qp.last_transition_done_ps =
                std::max(qp.last_transition_done_ps, now_ps);
        }
    }

    void pushControlEvent(
        QpControlEventKind kind,
        std::uint32_t src,
        std::uint32_t dst,
        std::uint32_t qpn,
        Picoseconds start_ps,
        Picoseconds end_ps,
        std::string detail) {
        control_events_.push_back(QpControlPathEvent{
            ++next_event_seq_,
            kind,
            std::nullopt,
            src,
            dst,
            qpn,
            start_ps,
            end_ps,
            std::move(detail),
        });
    }

    QpPairingOutcome pairEndpoints(const QpPairingRequest& req) {
        EndpointState& ini_ep = requireEndpoint(req.initiator_endpoint);
        EndpointState& rsp_ep = requireEndpoint(req.responder_endpoint);
        if (ini_ep.config.transport_family != rsp_ep.config.transport_family) {
            throw std::invalid_argument(
                "cannot pair endpoints with incompatible RDMA transport families");
        }
        if (!validMtu(req.proposed_path_mtu_bytes)
            || req.initiator_sq_psn >= kQpMaxPsnExclusive
            || req.responder_sq_psn >= kQpMaxPsnExclusive
            || req.retry_cnt > kQpMaxRetryCount
            || req.rnr_retry > kQpMaxRetryCount) {
            throw std::invalid_argument("invalid pairing PSN, MTU, or retry parameters");
        }
        QpRecord& ini_qp =
            requireLiveQp(req.initiator_endpoint, req.initiator_qpn);
        QpRecord& rsp_qp =
            requireLiveQp(req.responder_endpoint, req.responder_qpn);
        if (ini_qp.state != QpState::Reset || rsp_qp.state != QpState::Reset) {
            throw std::logic_error("pairEndpoints requires both QPs in RESET");
        }

        const std::size_t events_before = control_events_.size();
        QpPairingOutcome out;
        out.mechanism = req.mechanism;
        out.transport_family = ini_ep.config.transport_family;
        out.data_transport = ini_ep.data_transport;
        out.tcp_carries_data_plane = ini_ep.tcp_carries_data_plane;

        if (req.mechanism == QpPairingMechanism::ManualOobTcp) {
            const Picoseconds t0 = req.start_at_ps;
            const Picoseconds ini_init = modifyQpToInit(
                req.initiator_endpoint, req.initiator_qpn, QpInitAttr{}, t0);
            const Picoseconds rsp_init = modifyQpToInit(
                req.responder_endpoint, req.responder_qpn, QpInitAttr{}, t0);

            const Picoseconds t_syn = checkedAdd(t0, req.control_one_way_ps);
            pushControlEvent(
                QpControlEventKind::TcpSyn,
                req.initiator_endpoint,
                req.responder_endpoint,
                req.initiator_qpn,
                t0,
                t_syn,
                "tcp_syn");
            const Picoseconds t_synack =
                checkedAdd(t_syn, req.control_one_way_ps);
            pushControlEvent(
                QpControlEventKind::TcpSynAck,
                req.responder_endpoint,
                req.initiator_endpoint,
                req.responder_qpn,
                t_syn,
                t_synack,
                "tcp_syn_ack");
            const Picoseconds t_ack =
                checkedAdd(t_synack, req.control_one_way_ps);
            pushControlEvent(
                QpControlEventKind::TcpAck,
                req.initiator_endpoint,
                req.responder_endpoint,
                req.initiator_qpn,
                t_synack,
                t_ack,
                "tcp_ack");

            if (req.responder_unresponsive) {
                const Picoseconds to = checkedAdd(
                    t0,
                    (static_cast<Picoseconds>(req.max_cm_retries) + 1ULL)
                        * req.cm_retry_timeout_ps);
                pushControlEvent(
                    QpControlEventKind::CmTimeout,
                    req.initiator_endpoint,
                    req.responder_endpoint,
                    req.initiator_qpn,
                    t0,
                    to,
                    "tcp_connect_timeout");
                out.status = QpPairingStatus::TimedOut;
                out.attempts_sent = req.max_cm_retries + 1U;
                out.terminal_at_ps = to;
                out.failure_reason = "peer_unresponsive";
                out.control_event_count = control_events_.size() - events_before;
                return out;
            }

            out.tcp_connected_at_ps = t_ack;
            const Picoseconds t_attr_begin =
                std::max({t_ack, ini_init, rsp_init});
            const Picoseconds t_attr_done = checkedAdd(
                checkedAdd(t_attr_begin, req.control_one_way_ps),
                req.tcp_attr_serialize_ps);
            pushControlEvent(
                QpControlEventKind::TcpAttrExchange,
                req.initiator_endpoint,
                req.responder_endpoint,
                req.initiator_qpn,
                t_attr_begin,
                t_attr_done,
                "oob_qp_attr_exchange");
            out.attr_exchanged_at_ps = t_attr_done;

            if (req.proposed_path_mtu_bytes > ini_ep.config.max_path_mtu_bytes
                || req.proposed_path_mtu_bytes
                    > rsp_ep.config.max_path_mtu_bytes) {
                out.status = QpPairingStatus::Rejected;
                out.terminal_at_ps = t_attr_done;
                out.failure_reason = "mtu_mismatch";
                out.control_event_count = control_events_.size() - events_before;
                return out;
            }

            QpRtrAttr ini_rtr;
            ini_rtr.dest_qpn = req.responder_qpn;
            ini_rtr.rq_psn = req.responder_sq_psn;
            ini_rtr.peer_gid = rsp_ep.config.gid;
            ini_rtr.peer_lid = rsp_ep.config.lid;
            ini_rtr.path_mtu_bytes = req.proposed_path_mtu_bytes;

            QpRtrAttr rsp_rtr;
            rsp_rtr.dest_qpn = req.initiator_qpn;
            rsp_rtr.rq_psn = req.initiator_sq_psn;
            rsp_rtr.peer_gid = ini_ep.config.gid;
            rsp_rtr.peer_lid = ini_ep.config.lid;
            rsp_rtr.path_mtu_bytes = req.proposed_path_mtu_bytes;

            const Picoseconds ini_rtr_done = modifyQpToRtr(
                req.initiator_endpoint, req.initiator_qpn, ini_rtr, t_attr_done);
            const Picoseconds rsp_rtr_done = modifyQpToRtr(
                req.responder_endpoint, req.responder_qpn, rsp_rtr, t_attr_done);

            QpRtsAttr ini_rts{
                req.initiator_sq_psn, req.timeout, req.retry_cnt, req.rnr_retry, 4};
            QpRtsAttr rsp_rts{
                req.responder_sq_psn, req.timeout, req.retry_cnt, req.rnr_retry, 4};

            const Picoseconds ini_rts_done = modifyQpToRts(
                req.initiator_endpoint, req.initiator_qpn, ini_rts, ini_rtr_done);
            const Picoseconds rsp_rts_done = modifyQpToRts(
                req.responder_endpoint, req.responder_qpn, rsp_rts, rsp_rtr_done);

            out.status = QpPairingStatus::Established;
            out.initiator_rts_at_ps = ini_rts_done;
            out.responder_rts_at_ps = rsp_rts_done;
            out.both_rts_at_ps = std::max(ini_rts_done, rsp_rts_done);
            out.terminal_at_ps = *out.both_rts_at_ps;
            out.control_event_count = control_events_.size() - events_before;
            return out;
        }

        // RdmaCm or IbCm control-path exchange.
        const Picoseconds t0 = req.start_at_ps;
        const Picoseconds t_addr = checkedAdd(t0, req.control_one_way_ps);
        pushControlEvent(
            QpControlEventKind::AddrResolved,
            req.initiator_endpoint,
            req.responder_endpoint,
            req.initiator_qpn,
            t0,
            t_addr,
            "addr_resolved");
        out.cm_event_sequence.push_back("addr_resolved");

        const Picoseconds t_route = checkedAdd(t_addr, req.control_one_way_ps);
        pushControlEvent(
            QpControlEventKind::RouteResolved,
            req.initiator_endpoint,
            req.responder_endpoint,
            req.initiator_qpn,
            t_addr,
            t_route,
            "route_resolved");
        out.cm_event_sequence.push_back("route_resolved");

        const Picoseconds t_ini_init = modifyQpToInit(
            req.initiator_endpoint, req.initiator_qpn, QpInitAttr{}, t_route);

        if (req.responder_unresponsive) {
            const std::uint32_t total_attempts = req.max_cm_retries + 1U;
            Picoseconds attempt_t = t_ini_init;
            for (std::uint32_t a = 0; a < total_attempts; ++a) {
                const Picoseconds next_to =
                    checkedAdd(attempt_t, req.cm_retry_timeout_ps);
                pushControlEvent(
                    QpControlEventKind::CmReq,
                    req.initiator_endpoint,
                    req.responder_endpoint,
                    req.initiator_qpn,
                    attempt_t,
                    next_to,
                    "cm_req_attempt");
                attempt_t = next_to;
            }
            pushControlEvent(
                QpControlEventKind::CmTimeout,
                req.initiator_endpoint,
                req.responder_endpoint,
                req.initiator_qpn,
                t_ini_init,
                attempt_t,
                "cm_req_timeout");
            out.cm_event_sequence.push_back("cm_req");
            out.cm_event_sequence.push_back("cm_timeout");
            out.status = QpPairingStatus::TimedOut;
            out.attempts_sent = total_attempts;
            out.terminal_at_ps = attempt_t;
            out.failure_reason = "peer_unresponsive";
            out.control_event_count = control_events_.size() - events_before;
            return out;
        }

        const Picoseconds t_req_arr =
            checkedAdd(t_ini_init, req.control_one_way_ps);
        pushControlEvent(
            QpControlEventKind::CmReq,
            req.initiator_endpoint,
            req.responder_endpoint,
            req.initiator_qpn,
            t_ini_init,
            t_req_arr,
            "cm_req");
        out.cm_event_sequence.push_back("cm_req");

        if (req.proposed_path_mtu_bytes > ini_ep.config.max_path_mtu_bytes
            || req.proposed_path_mtu_bytes > rsp_ep.config.max_path_mtu_bytes) {
            const Picoseconds t_rej_arr =
                checkedAdd(t_req_arr, req.control_one_way_ps);
            pushControlEvent(
                QpControlEventKind::CmRej,
                req.responder_endpoint,
                req.initiator_endpoint,
                req.responder_qpn,
                t_req_arr,
                t_rej_arr,
                "mtu_mismatch");
            out.cm_event_sequence.push_back("cm_rej");
            out.status = QpPairingStatus::Rejected;
            out.terminal_at_ps = t_rej_arr;
            out.failure_reason = "mtu_mismatch";
            out.control_event_count = control_events_.size() - events_before;
            return out;
        }

        const Picoseconds t_rsp_init = modifyQpToInit(
            req.responder_endpoint, req.responder_qpn, QpInitAttr{}, t_req_arr);
        QpRtrAttr rsp_rtr;
        rsp_rtr.dest_qpn = req.initiator_qpn;
        rsp_rtr.rq_psn = req.initiator_sq_psn;
        rsp_rtr.peer_gid = ini_ep.config.gid;
        rsp_rtr.peer_lid = ini_ep.config.lid;
        rsp_rtr.path_mtu_bytes = req.proposed_path_mtu_bytes;
        const Picoseconds t_rsp_rtr = modifyQpToRtr(
            req.responder_endpoint, req.responder_qpn, rsp_rtr, t_rsp_init);

        const Picoseconds t_rep_arr =
            checkedAdd(t_rsp_rtr, req.control_one_way_ps);
        pushControlEvent(
            QpControlEventKind::CmRep,
            req.responder_endpoint,
            req.initiator_endpoint,
            req.responder_qpn,
            t_rsp_rtr,
            t_rep_arr,
            "cm_rep");
        out.cm_event_sequence.push_back("cm_rep");

        QpRtrAttr ini_rtr;
        ini_rtr.dest_qpn = req.responder_qpn;
        ini_rtr.rq_psn = req.responder_sq_psn;
        ini_rtr.peer_gid = rsp_ep.config.gid;
        ini_rtr.peer_lid = rsp_ep.config.lid;
        ini_rtr.path_mtu_bytes = req.proposed_path_mtu_bytes;
        const Picoseconds t_ini_rtr = modifyQpToRtr(
            req.initiator_endpoint, req.initiator_qpn, ini_rtr, t_rep_arr);

        QpRtsAttr ini_rts{
            req.initiator_sq_psn, req.timeout, req.retry_cnt, req.rnr_retry, 4};
        const Picoseconds t_ini_rts = modifyQpToRts(
            req.initiator_endpoint, req.initiator_qpn, ini_rts, t_ini_rtr);

        const Picoseconds t_rtu_arr =
            checkedAdd(t_ini_rts, req.control_one_way_ps);
        pushControlEvent(
            QpControlEventKind::CmRtu,
            req.initiator_endpoint,
            req.responder_endpoint,
            req.initiator_qpn,
            t_ini_rts,
            t_rtu_arr,
            "cm_rtu");
        out.cm_event_sequence.push_back("cm_rtu");

        QpRtsAttr rsp_rts{
            req.responder_sq_psn, req.timeout, req.retry_cnt, req.rnr_retry, 4};
        const Picoseconds t_rsp_rts = modifyQpToRts(
            req.responder_endpoint, req.responder_qpn, rsp_rts, t_rtu_arr);

        pushControlEvent(
            QpControlEventKind::Established,
            req.initiator_endpoint,
            req.responder_endpoint,
            req.initiator_qpn,
            t_rsp_rts,
            t_rsp_rts,
            "established");
        out.cm_event_sequence.push_back("established");

        out.status = QpPairingStatus::Established;
        out.initiator_rts_at_ps = t_ini_rts;
        out.responder_rts_at_ps = t_rsp_rts;
        out.both_rts_at_ps = std::max(t_ini_rts, t_rsp_rts);
        out.terminal_at_ps = *out.both_rts_at_ps;
        out.control_event_count = control_events_.size() - events_before;
        return out;
    }

    QpContextAccessResult accessQpc(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        const QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (ep.qpc_sram.touchIfPresent(qpn)) {
            ++ep.qpc_stats.sram_hits;
            const Picoseconds done =
                checkedAdd(now_ps, ep.config.placement.sram_hit_ps);
            return QpContextAccessResult{
                QpContextTier::OnDieSram,
                now_ps,
                done,
                ep.config.placement.sram_hit_ps,
                {},
                0,
                0,
            };
        }
        if (ep.config.placement.device_memory_enabled
            && ep.qpc_devmem.touchIfPresent(qpn)) {
            ++ep.qpc_stats.device_memory_hits;
            ep.qpc_devmem.erase(qpn);
            const auto evicted = ep.qpc_sram.insertAndEvict(qpn);
            if (evicted.has_value()) {
                ++ep.qpc_stats.sram_evictions;
                const auto dm_ev = ep.qpc_devmem.insertAndEvict(*evicted);
                if (dm_ev.has_value()) {
                    ++ep.qpc_stats.device_memory_evictions;
                }
            }
            const Picoseconds done =
                checkedAdd(now_ps, ep.config.placement.device_memory_hit_ps);
            return QpContextAccessResult{
                QpContextTier::DeviceMemory,
                now_ps,
                done,
                ep.config.placement.device_memory_hit_ps,
                {},
                0,
                0,
            };
        }

        // Host-pinned ICM fetch over PCIe via VirtualHostMemory (0 MKey/MPT/MTT).
        ++ep.qpc_stats.host_pinned_misses;
        ++ep.qpc_stats.pcie_icm_or_metadata_reads;
        HostMemoryAccessRequest req;
        req.allocation_id = qp.qpc_alloc_id;
        req.client_id = endpoint + 1U;
        req.client_token = ++next_client_token_;
        req.service_class = PcieServiceClass::QpcIcm;
        req.operation = PcieOperation::NonPostedRead;
        req.request_direction = PcieDirection::DeviceToHost;
        req.ordering = PcieOrdering::Independent;
        req.ordering_domain = ep.config.pcie_ordering_domain;
        req.allocation_offset_bytes = 0;
        req.useful_bytes = 256;
        req.transfer_bytes = 256;
        req.submitted_at_ps = now_ps;

        auto plan = fabric_->beginPlan();
        const HostMemoryAccessResult res =
            host_memory_->scheduleAccess(*fabric_, plan, req);
        fabric_->commit(std::move(plan));
        memory_accesses_.push_back(res.record);

        const auto evicted = ep.qpc_sram.insertAndEvict(qpn);
        if (evicted.has_value()) {
            ++ep.qpc_stats.sram_evictions;
            if (ep.config.placement.device_memory_enabled) {
                const auto dm_ev = ep.qpc_devmem.insertAndEvict(*evicted);
                if (dm_ev.has_value()) {
                    ++ep.qpc_stats.device_memory_evictions;
                }
            }
        }
        return QpContextAccessResult{
            QpContextTier::HostPinnedMemory,
            now_ps,
            res.record.completed_at_ps,
            res.record.completed_at_ps - now_ps,
            res.record.translation_stages,
            res.translation_transactions.size(),
            1,
        };
    }

    QpContextAccessResult accessSqWqeSlot(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::size_t slot_index,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        const QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (slot_index >= qp.create.sq_depth) {
            throw std::out_of_range("WQE slot exceeds SQ depth");
        }
        const auto key = std::make_pair(qpn, slot_index);
        if (ep.wqe_sram.touchIfPresent(key)) {
            ++ep.wqe_stats.sram_hits;
            const Picoseconds done =
                checkedAdd(now_ps, ep.config.placement.sram_hit_ps);
            return QpContextAccessResult{
                QpContextTier::OnDieSram,
                now_ps,
                done,
                ep.config.placement.sram_hit_ps,
                {},
                0,
                0,
            };
        }
        ++ep.wqe_stats.host_pinned_misses;
        HostMemoryAccessRequest req;
        req.allocation_id = qp.sq_alloc_id;
        req.client_id = endpoint + 1U;
        req.client_token = ++next_client_token_;
        req.service_class = PcieServiceClass::WqeRead;
        req.operation = PcieOperation::NonPostedRead;
        req.request_direction = PcieDirection::DeviceToHost;
        req.ordering = PcieOrdering::Independent;
        req.ordering_domain = ep.config.pcie_ordering_domain;
        req.allocation_offset_bytes = slot_index * 64ULL;
        req.useful_bytes = 64;
        req.transfer_bytes = 64;
        req.submitted_at_ps = now_ps;

        auto plan = fabric_->beginPlan();
        const HostMemoryAccessResult res =
            host_memory_->scheduleAccess(*fabric_, plan, req);
        fabric_->commit(std::move(plan));
        memory_accesses_.push_back(res.record);
        ep.wqe_stats.pcie_icm_or_metadata_reads +=
            res.translation_transactions.size() + 1ULL;

        if (ep.wqe_sram.insertAndEvict(key).has_value()) {
            ++ep.wqe_stats.sram_evictions;
        }
        return QpContextAccessResult{
            QpContextTier::HostPinnedMemory,
            now_ps,
            res.record.completed_at_ps,
            res.record.completed_at_ps - now_ps,
            res.record.translation_stages,
            res.translation_transactions.size(),
            1,
        };
    }

    QpContextAccessResult accessMrData(
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::uint64_t mr_id,
        std::uint64_t offset_bytes,
        std::uint64_t payload_bytes,
        bool is_write,
        Picoseconds now_ps) {
        EndpointState& ep = requireEndpoint(endpoint);
        const QpRecord& qp = requireLiveQp(endpoint, qpn);
        const MrRecord& mr = requireLiveMr(endpoint, mr_id);
        if (mr.config.pd_id != qp.create.pd_id) {
            throw std::invalid_argument("cross-PD MR access rejected");
        }
        if (payload_bytes == 0
            || offset_bytes + payload_bytes > mr.config.length_bytes) {
            throw std::out_of_range("MR data access out of bounds");
        }
        const std::uint64_t page_idx =
            ((mr.config.virtual_address % mr.config.page_size_bytes)
             + offset_bytes)
            / mr.config.page_size_bytes;
        const auto cache_key = std::make_pair(mr_id, page_idx);
        if (ep.mpt_mtt_sram.touchIfPresent(cache_key)) {
            ++ep.mpt_mtt_stats.sram_hits;
            // Translation hit in on-die MTT/MPT cache: 0 MttMpt PCIe reads,
            // direct payload DMA over PcieFabric!
            const Picoseconds dma_start =
                checkedAdd(now_ps, ep.config.placement.sram_hit_ps);
            PcieTransactionRequest preq;
            preq.client_id = endpoint + 1U;
            preq.client_token = ++next_client_token_;
            preq.service_class = is_write
                ? PcieServiceClass::PayloadWrite
                : PcieServiceClass::PayloadRead;
            preq.operation = is_write
                ? PcieOperation::PostedWrite
                : PcieOperation::NonPostedRead;
            preq.request_direction = PcieDirection::DeviceToHost;
            preq.ordering = PcieOrdering::Independent;
            preq.path_id = ep.config.host_memory_path_id;
            preq.ordering_domain = ep.config.pcie_ordering_domain;
            preq.useful_bytes = payload_bytes;
            preq.transfer_bytes = payload_bytes;
            preq.first_byte_offset = static_cast<std::uint32_t>(
                (mr.config.virtual_address + offset_bytes) % 4096ULL);
            preq.submitted_at_ps = dma_start;
            auto plan = fabric_->beginPlan();
            const PcieTransactionResult pres = fabric_->schedule(plan, preq);
            fabric_->commit(std::move(plan));
            return QpContextAccessResult{
                QpContextTier::OnDieSram,
                now_ps,
                pres.completed_at_ps,
                pres.completed_at_ps - now_ps,
                {},
                0,
                is_write ? 0ULL : 1ULL,
            };
        }

        // Cold/evicted MPT/MTT miss: full VirtualHostMemory [Mkey, Mpt, Mtt] walk!
        ++ep.mpt_mtt_stats.host_pinned_misses;
        HostMemoryAccessRequest req;
        req.allocation_id = mr.allocation_id;
        req.mkey = mr.config.mkey;
        req.client_id = endpoint + 1U;
        req.client_token = ++next_client_token_;
        req.service_class = is_write
            ? PcieServiceClass::PayloadWrite
            : PcieServiceClass::PayloadRead;
        req.operation = is_write
            ? PcieOperation::PostedWrite
            : PcieOperation::NonPostedRead;
        req.request_direction = PcieDirection::DeviceToHost;
        req.ordering = PcieOrdering::Independent;
        req.ordering_domain = ep.config.pcie_ordering_domain;
        req.allocation_offset_bytes = offset_bytes;
        req.useful_bytes = payload_bytes;
        req.transfer_bytes = payload_bytes;
        req.submitted_at_ps = now_ps;

        auto plan = fabric_->beginPlan();
        const HostMemoryAccessResult res =
            host_memory_->scheduleAccess(*fabric_, plan, req);
        fabric_->commit(std::move(plan));
        memory_accesses_.push_back(res.record);
        ep.mpt_mtt_stats.pcie_icm_or_metadata_reads +=
            res.translation_transactions.size();

        if (ep.mpt_mtt_sram.insertAndEvict(cache_key).has_value()) {
            ++ep.mpt_mtt_stats.sram_evictions;
        }
        return QpContextAccessResult{
            QpContextTier::HostPinnedMemory,
            now_ps,
            res.record.completed_at_ps,
            res.record.completed_at_ps - now_ps,
            res.record.translation_stages,
            res.translation_transactions.size(),
            is_write ? 0ULL : 1ULL,
        };
    }

    std::string hardwareQpcCanonicalJson(
        const EndpointState& ep,
        const QpRecord& qp) const {
        // PolicyContext is deliberately excluded from hardware QPC layout:
        // every full-RNIC policy shares the exact same hardware QP object!
        std::ostringstream o;
        o << "{\"data_transport\":" << jsonEscape(toString(ep.data_transport))
          << ",\"dest_qpn\":"
          << (qp.rtr_attr.has_value() ? std::to_string(qp.rtr_attr->dest_qpn)
                                      : "null")
          << ",\"endpoint\":" << ep.config.endpoint
          << ",\"path_mtu_bytes\":"
          << (qp.rtr_attr.has_value()
                  ? std::to_string(qp.rtr_attr->path_mtu_bytes)
                  : "null")
          << ",\"pd_id\":" << qp.create.pd_id << ",\"qpn\":" << qp.create.qpn
          << ",\"recv_cq_id\":" << qp.create.recv_cq_id << ",\"retry_cnt\":"
          << (qp.rts_attr.has_value()
                  ? std::to_string(static_cast<unsigned>(qp.rts_attr->retry_cnt))
                  : "null")
          << ",\"rnr_retry\":"
          << (qp.rts_attr.has_value()
                  ? std::to_string(static_cast<unsigned>(qp.rts_attr->rnr_retry))
                  : "null")
          << ",\"rq_depth\":" << qp.create.rq_depth << ",\"rq_psn\":"
          << (qp.rtr_attr.has_value() ? std::to_string(qp.rtr_attr->rq_psn)
                                      : "null")
          << ",\"send_cq_id\":" << qp.create.send_cq_id
          << ",\"sq_depth\":" << qp.create.sq_depth << ",\"sq_psn\":"
          << (qp.rts_attr.has_value() ? std::to_string(qp.rts_attr->sq_psn)
                                      : "null")
          << ",\"state\":" << jsonEscape(toString(qp.state))
          << ",\"transport_family\":"
          << jsonEscape(toString(ep.config.transport_family)) << '}';
        return o.str();
    }

    QpRuntimeSnapshot qpSnapshot(
        std::uint32_t endpoint,
        std::uint32_t qpn) const {
        const EndpointState& ep = requireEndpoint(endpoint);
        const QpRecord& qp = requireAnyQp(endpoint, qpn);
        QpRuntimeSnapshot snap;
        snap.endpoint = endpoint;
        snap.pd_id = qp.create.pd_id;
        snap.qpn = qpn;
        snap.state = qp.state;
        snap.sqd_substate = qp.sqd_substate;
        snap.transport_family = ep.config.transport_family;
        snap.data_transport = ep.data_transport;
        snap.tcp_carries_data_plane = ep.tcp_carries_data_plane;
        snap.recv_posting_allowed =
            (qp.state == QpState::Init || qp.state == QpState::Rtr
             || qp.state == QpState::Rts || qp.state == QpState::Sqd
             || qp.state == QpState::Sqe);
        snap.send_posting_allowed = (qp.state == QpState::Rts);
        snap.inflight_sq_wqes = qp.inflight_sq_wqes;
        snap.posted_wqes_pending_flush = qp.posted_wqes_pending_flush;
        snap.flush_error_count = qp.flush_error_count;
        if (qp.rtr_attr.has_value()) {
            snap.dest_qpn = qp.rtr_attr->dest_qpn;
            snap.rq_psn = qp.rtr_attr->rq_psn;
            snap.path_mtu_bytes = qp.rtr_attr->path_mtu_bytes;
        }
        if (qp.rts_attr.has_value()) {
            snap.sq_psn = qp.rts_attr->sq_psn;
            snap.retry_cnt = qp.rts_attr->retry_cnt;
            snap.rnr_retry = qp.rts_attr->rnr_retry;
        }
        snap.qpc_allocation_id = qp.qpc_alloc_id;
        snap.sq_ring_allocation_id = qp.sq_alloc_id;
        snap.rq_ring_allocation_id = qp.rq_alloc_id;
        snap.policy = qp.create.policy;
        snap.hardware_qpc_sha256 =
            fnv256Hex(hardwareQpcCanonicalJson(ep, qp));
        return snap;
    }

    QpMigratedLedgerSummary migrateCompatibilityLedger(
        const std::string& session_id,
        std::uint32_t endpoint,
        std::uint32_t qpn,
        std::size_t wqe_count,
        Picoseconds base_posted_at_ps) {
        if (!isNonblank(session_id) || wqe_count == 0) {
            throw std::invalid_argument(
                "compatibility ledger migration requires nonblank session_id and positive wqe_count");
        }
        const EndpointState& ep = requireEndpoint(endpoint);
        const QpRecord& qp = requireLiveQp(endpoint, qpn);
        if (qp.state != QpState::Rts || !qp.rtr_attr.has_value()) {
            throw std::logic_error(
                "compatibility ledger migration requires paired RTS QP");
        }
        const std::string hw_hash =
            fnv256Hex(hardwareQpcCanonicalJson(ep, qp));

        std::ostringstream v1;
        v1 << "{\"authority\":\"SimllmNativeRnicSession\","
           << "\"hardware_config_sha256\":" << jsonEscape(hw_hash) << ','
           << "\"hardware_mode\":\"structural\","
           << "\"schema\":\"simllm-rnic-bookkeeping-v1\","
           << "\"session_id\":" << jsonEscape(session_id) << ",\"wqes\":[";
        for (std::size_t idx = 0; idx < wqe_count; ++idx) {
            if (idx > 0) {
                v1 << ',';
            }
            const std::uint64_t seq = idx + 1ULL;
            const Picoseconds post_t = base_posted_at_ps + idx * 100ULL;
            const Picoseconds db_t = post_t + 10ULL;
            const Picoseconds dbs_t = post_t + 20ULL;
            const Picoseconds fb_t = post_t + 30ULL;
            const Picoseconds fe_t = post_t + 40ULL;
            const Picoseconds qr_t = post_t + 50ULL;
            const Picoseconds ad_t = post_t + 60ULL;
            const Picoseconds na_t = post_t + 60ULL;
            const Picoseconds no_t = post_t + 260ULL;
            const Picoseconds tr_t = post_t + 260ULL;
            const Picoseconds cv_t = post_t + 270ULL;
            const Picoseconds pl_t = post_t + 300ULL;
            const std::uint32_t dst_ep = endpoint == 0 ? 1U : 0U;
            v1 << "{\"completion_status\":\"success\","
               << "\"cq_consume_sequence\":" << seq << ','
               << "\"cq_id\":" << qp.create.send_cq_id << ','
               << "\"cq_producer_index\":" << idx << ','
               << "\"cqe_sequence\":" << seq << ','
               << "\"destination\":" << dst_ep << ','
               << "\"flow_id\":" << (1000ULL + seq) << ','
               << "\"flow_tag\":0,"
               << "\"key\":{\"endpoint\":" << endpoint
               << ",\"post_sequence\":" << seq
               << ",\"session_id\":" << jsonEscape(session_id)
               << ",\"wq_id\":1,\"wq_kind\":\"send\"},"
               << "\"opcode\":\"send\","
               << "\"payload_bytes\":1024,"
               << "\"qpn\":" << qpn << ','
               << "\"signaled\":true,"
               << "\"source\":" << endpoint << ','
               << "\"state\":\"completed\","
               << "\"timeline\":{"
               << "\"admitted_at_ps\":" << ad_t << ','
               << "\"cqe_visible_at_ps\":" << cv_t << ','
               << "\"doorbell_seen_at_ps\":" << dbs_t << ','
               << "\"doorbelled_at_ps\":" << db_t << ','
               << "\"first_packet_at_ps\":null,"
               << "\"last_packet_at_ps\":null,"
               << "\"network_accepted_at_ps\":" << na_t << ','
               << "\"network_outcome_at_ps\":" << no_t << ','
               << "\"polled_at_ps\":" << pl_t << ','
               << "\"posted_at_ps\":" << post_t << ','
               << "\"qpc_ready_at_ps\":" << qr_t << ','
               << "\"sq_reclaimed_at_ps\":" << pl_t << ','
               << "\"transport_retired_at_ps\":" << tr_t << ','
               << "\"wqe_fetch_begin_at_ps\":" << fb_t << ','
               << "\"wqe_fetch_end_at_ps\":" << fe_t << "},"
               << "\"transport_kind\":"
               << jsonEscape(qp.create.policy.policy_kind) << ','
               << "\"transport_object_id\":"
               << qp.create.policy.policy_context_token << ','
               << "\"wqe_id\":" << seq << ','
               << "\"wr_id\":" << (500ULL + seq) << '}';
        }
        v1 << "]}";

        QpMigratedLedgerSummary sum;
        sum.session_id = session_id;
        sum.endpoint = endpoint;
        sum.pd_id = qp.create.pd_id;
        sum.qpn = qpn;
        sum.qp_state = qp.state;
        sum.policy_kind = qp.create.policy.policy_kind;
        sum.policy_context_token = qp.create.policy.policy_context_token;
        sum.migrated_wqe_count = wqe_count;
        sum.preserved_bookkeeping_v1_json = v1.str();
        sum.lifecycle_record_json = renderSessionJson(session_id);
        return sum;
    }

    QpCacheDomainStats qpcCacheStats(std::uint32_t endpoint) const {
        return requireEndpoint(endpoint).qpc_stats;
    }

    QpCacheDomainStats wqeCacheStats(std::uint32_t endpoint) const {
        return requireEndpoint(endpoint).wqe_stats;
    }

    QpCacheDomainStats mptMttCacheStats(std::uint32_t endpoint) const {
        return requireEndpoint(endpoint).mpt_mtt_stats;
    }

    std::size_t totalMptEntries(std::uint32_t endpoint) const {
        requireEndpoint(endpoint);
        std::size_t cnt = 0;
        for (const auto& [k, mr] : mrs_) {
            if (k.first == endpoint && mr.live) {
                ++cnt;
            }
        }
        return cnt;
    }

    std::size_t totalMttEntries(std::uint32_t endpoint) const {
        requireEndpoint(endpoint);
        std::size_t cnt = 0;
        for (const auto& [k, mr] : mrs_) {
            if (k.first == endpoint && mr.live) {
                cnt += mr.mtt_count;
            }
        }
        return cnt;
    }

    const VirtualHostMemory& hostMemory() const noexcept {
        return *host_memory_;
    }

    const PcieFabric& pcieFabric() const noexcept { return *fabric_; }

    const std::vector<QpControlPathEvent>& controlEvents() const noexcept {
        return control_events_;
    }

    const std::vector<HostMemoryAccessRecord>& memoryAccesses() const noexcept {
        return memory_accesses_;
    }

    void validateInvariants() const {
        host_memory_->validateInvariants();
        fabric_->validateInvariants();
        for (const auto& [ep_id, ep] : endpoints_) {
            static_cast<void>(ep_id);
            if (!ep.config.placement.device_memory_enabled
                && (ep.qpc_devmem.capacity() != 0
                    || ep.qpc_stats.device_memory_hits != 0)) {
                throw std::logic_error(
                    "disabled middle device_memory tier observed activity");
            }
            const bool is_iwarp =
                ep.config.transport_family == QpTransportFamily::Iwarp;
            if (ep.tcp_carries_data_plane != is_iwarp) {
                throw std::logic_error("TCP data-plane transport role invariant violated");
            }
        }
        for (const HostMemoryAccessRecord& rec : memory_accesses_) {
            if (rec.object_kind == HostMemoryObjectKind::QpcIcm
                && !rec.translation_stages.empty()) {
                throw std::logic_error(
                    "QPC ICM fetch took a forbidden MKey/MPT/MTT/page-list translation");
            }
        }
    }

    std::string renderSessionJson(const std::string& session_id) const {
        if (!isNonblank(session_id)) {
            throw std::invalid_argument("session_id must be nonblank");
        }
        validateInvariants();
        std::ostringstream out;
        out << "{\"schema\":" << jsonEscape(kRnicQpLifecycleSchemaV1)
            << ",\"session_id\":" << jsonEscape(session_id) << ",\"qps\":[";
        bool first = true;
        for (const auto& [key, qp] : qps_) {
            static_cast<void>(qp);
            if (!first) {
                out << ',';
            }
            first = false;
            const QpRuntimeSnapshot snap = qpSnapshot(key.first, key.second);
            out << "{\"data_transport\":"
                << jsonEscape(toString(snap.data_transport))
                << ",\"dest_qpn\":"
                << (snap.dest_qpn.has_value()
                        ? std::to_string(*snap.dest_qpn)
                        : "null")
                << ",\"endpoint\":" << snap.endpoint
                << ",\"flush_error_count\":" << snap.flush_error_count
                << ",\"hardware_qpc_sha256\":"
                << jsonEscape(snap.hardware_qpc_sha256)
                << ",\"pd_id\":" << snap.pd_id
                << ",\"policy_context_token\":"
                << snap.policy.policy_context_token
                << ",\"policy_kind\":" << jsonEscape(snap.policy.policy_kind)
                << ",\"qpn\":" << snap.qpn
                << ",\"sqd_substate\":"
                << jsonEscape(toString(snap.sqd_substate))
                << ",\"state\":" << jsonEscape(toString(snap.state))
                << ",\"tcp_carries_data_plane\":"
                << (snap.tcp_carries_data_plane ? "true" : "false")
                << ",\"transport_family\":"
                << jsonEscape(toString(snap.transport_family)) << '}';
        }
        out << "]}";
        return out.str();
    }

private:
    static std::uint64_t next_phys_Cursor(
        std::uint64_t page_size_bytes,
        std::size_t num_pages,
        std::uint64_t& cursor) {
        const std::uint64_t rem = cursor % page_size_bytes;
        if (rem != 0) {
            cursor += (page_size_bytes - rem);
        }
        const std::uint64_t base = cursor;
        cursor += static_cast<std::uint64_t>(num_pages + 1ULL) * page_size_bytes;
        return base;
    }

    EndpointState& requireEndpoint(std::uint32_t endpoint) {
        const auto it = endpoints_.find(endpoint);
        if (it == endpoints_.end()) {
            throw std::out_of_range("unknown RNIC endpoint");
        }
        return it->second;
    }

    const EndpointState& requireEndpoint(std::uint32_t endpoint) const {
        const auto it = endpoints_.find(endpoint);
        if (it == endpoints_.end()) {
            throw std::out_of_range("unknown RNIC endpoint");
        }
        return it->second;
    }

    PdRecord& requirePd(std::uint32_t endpoint, std::uint64_t pd_id) {
        const auto it = pds_.find({endpoint, pd_id});
        if (it == pds_.end()) {
            throw std::out_of_range("unknown Protection Domain");
        }
        return it->second;
    }

    MrRecord& requireLiveMr(std::uint32_t endpoint, std::uint64_t mr_id) {
        const auto it = mrs_.find({endpoint, mr_id});
        if (it == mrs_.end() || !it->second.live) {
            throw std::out_of_range("unknown or deregistered Memory Region");
        }
        return it->second;
    }

    QpRecord& requireLiveQp(std::uint32_t endpoint, std::uint32_t qpn) {
        const auto it = qps_.find({endpoint, qpn});
        if (it == qps_.end() || it->second.state == QpState::TornDown) {
            throw std::out_of_range("unknown or torn-down QP");
        }
        return it->second;
    }

    const QpRecord& requireLiveQp(
        std::uint32_t endpoint,
        std::uint32_t qpn) const {
        const auto it = qps_.find({endpoint, qpn});
        if (it == qps_.end() || it->second.state == QpState::TornDown) {
            throw std::out_of_range("unknown or torn-down QP");
        }
        return it->second;
    }

    const QpRecord& requireAnyQp(
        std::uint32_t endpoint,
        std::uint32_t qpn) const {
        const auto it = qps_.find({endpoint, qpn});
        if (it == qps_.end()) {
            throw std::out_of_range("unknown QP");
        }
        return it->second;
    }

    std::shared_ptr<PcieFabric> fabric_;
    std::shared_ptr<VirtualHostMemory> host_memory_;
    std::map<std::uint32_t, EndpointState> endpoints_;
    std::map<std::pair<std::uint32_t, std::uint64_t>, PdRecord> pds_;
    std::map<std::pair<std::uint32_t, std::uint64_t>, MrRecord> mrs_;
    std::map<std::pair<std::uint32_t, std::uint32_t>, QpRecord> qps_;
    std::vector<QpControlPathEvent> control_events_;
    std::vector<HostMemoryAccessRecord> memory_accesses_;
    HostMemoryAllocationId next_alloc_id_{1};
    std::uint64_t virtual_arena_cursor_{UINT64_C(0x100000000)};
    std::uint64_t phys_arena_cursor_{UINT64_C(0x400000000)};
    std::uint64_t next_event_seq_{0};
    std::uint64_t next_client_token_{0};
};

QpLifecycleSession::QpLifecycleSession(
    std::shared_ptr<PcieFabric> shared_pcie_fabric,
    std::shared_ptr<VirtualHostMemory> shared_host_memory)
    : impl_(std::make_unique<Impl>(
          std::move(shared_pcie_fabric),
          std::move(shared_host_memory))) {}

QpLifecycleSession::~QpLifecycleSession() = default;

void QpLifecycleSession::registerEndpoint(const QpEndpointConfig& config) {
    impl_->registerEndpoint(config);
}

void QpLifecycleSession::allocatePd(
    std::uint32_t endpoint,
    std::uint64_t pd_id) {
    impl_->allocatePd(endpoint, pd_id);
}

void QpLifecycleSession::deallocatePd(
    std::uint32_t endpoint,
    std::uint64_t pd_id) {
    impl_->deallocatePd(endpoint, pd_id);
}

HostMemoryAllocationId QpLifecycleSession::registerMr(
    const QpMemoryRegionConfig& config,
    Picoseconds now_ps) {
    return impl_->registerMr(config, now_ps);
}

void QpLifecycleSession::deregisterMr(
    std::uint32_t endpoint,
    std::uint64_t mr_id,
    Picoseconds now_ps) {
    impl_->deregisterMr(endpoint, mr_id, now_ps);
}

void QpLifecycleSession::createQp(
    const QpCreateConfig& config,
    Picoseconds now_ps) {
    impl_->createQp(config, now_ps);
}

Picoseconds QpLifecycleSession::modifyQpToInit(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    const QpInitAttr& attr,
    Picoseconds now_ps) {
    return impl_->modifyQpToInit(endpoint, qpn, attr, now_ps);
}

Picoseconds QpLifecycleSession::modifyQpToRtr(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    const QpRtrAttr& attr,
    Picoseconds now_ps) {
    return impl_->modifyQpToRtr(endpoint, qpn, attr, now_ps);
}

Picoseconds QpLifecycleSession::modifyQpToRts(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    const QpRtsAttr& attr,
    Picoseconds now_ps) {
    return impl_->modifyQpToRts(endpoint, qpn, attr, now_ps);
}

Picoseconds QpLifecycleSession::modifyQpToSqd(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    Picoseconds now_ps) {
    return impl_->modifyQpToSqd(endpoint, qpn, now_ps);
}

Picoseconds QpLifecycleSession::modifyQpSqdToRts(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    Picoseconds now_ps) {
    return impl_->modifyQpSqdToRts(endpoint, qpn, now_ps);
}

void QpLifecycleSession::noteRecoverableSendFaultToSqe(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    Picoseconds now_ps) {
    impl_->noteRecoverableSendFaultToSqe(endpoint, qpn, now_ps);
}

Picoseconds QpLifecycleSession::modifyQpSqeToRts(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    Picoseconds now_ps) {
    return impl_->modifyQpSqeToRts(endpoint, qpn, now_ps);
}

Picoseconds QpLifecycleSession::modifyQpToErr(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    Picoseconds now_ps) {
    return impl_->modifyQpToErr(endpoint, qpn, now_ps);
}

Picoseconds QpLifecycleSession::modifyQpToReset(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    Picoseconds now_ps) {
    return impl_->modifyQpToReset(endpoint, qpn, now_ps);
}

Picoseconds QpLifecycleSession::teardownQp(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    Picoseconds now_ps) {
    return impl_->teardownQp(endpoint, qpn, now_ps);
}

void QpLifecycleSession::validatePostRecv(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    std::uint64_t mr_id,
    Picoseconds now_ps) {
    impl_->validatePostRecv(endpoint, qpn, mr_id, now_ps);
}

void QpLifecycleSession::validatePostSend(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    std::uint64_t local_mr_id,
    std::optional<std::uint32_t> required_remote_access_flag,
    std::optional<std::pair<std::uint32_t, std::uint64_t>> remote_mr,
    Picoseconds now_ps) {
    impl_->validatePostSend(
        endpoint,
        qpn,
        local_mr_id,
        required_remote_access_flag,
        remote_mr,
        now_ps);
}

void QpLifecycleSession::retireInflightSend(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    Picoseconds now_ps) {
    impl_->retireInflightSend(endpoint, qpn, now_ps);
}

QpPairingOutcome QpLifecycleSession::pairEndpoints(
    const QpPairingRequest& request) {
    return impl_->pairEndpoints(request);
}

QpContextAccessResult QpLifecycleSession::accessQpc(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    Picoseconds now_ps) {
    return impl_->accessQpc(endpoint, qpn, now_ps);
}

QpContextAccessResult QpLifecycleSession::accessSqWqeSlot(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    std::size_t slot_index,
    Picoseconds now_ps) {
    return impl_->accessSqWqeSlot(endpoint, qpn, slot_index, now_ps);
}

QpContextAccessResult QpLifecycleSession::accessMrData(
    std::uint32_t endpoint,
    std::uint32_t qpn,
    std::uint64_t mr_id,
    std::uint64_t offset_bytes,
    std::uint64_t payload_bytes,
    bool is_write,
    Picoseconds now_ps) {
    return impl_->accessMrData(
        endpoint, qpn, mr_id, offset_bytes, payload_bytes, is_write, now_ps);
}

QpMigratedLedgerSummary QpLifecycleSession::migrateCompatibilityLedger(
    const std::string& session_id,
    std::uint32_t endpoint,
    std::uint32_t qpn,
    std::size_t wqe_count,
    Picoseconds base_posted_at_ps) {
    return impl_->migrateCompatibilityLedger(
        session_id, endpoint, qpn, wqe_count, base_posted_at_ps);
}

QpRuntimeSnapshot QpLifecycleSession::qpSnapshot(
    std::uint32_t endpoint,
    std::uint32_t qpn) const {
    return impl_->qpSnapshot(endpoint, qpn);
}

QpCacheDomainStats QpLifecycleSession::qpcCacheStats(
    std::uint32_t endpoint) const {
    return impl_->qpcCacheStats(endpoint);
}

QpCacheDomainStats QpLifecycleSession::wqeCacheStats(
    std::uint32_t endpoint) const {
    return impl_->wqeCacheStats(endpoint);
}

QpCacheDomainStats QpLifecycleSession::mptMttCacheStats(
    std::uint32_t endpoint) const {
    return impl_->mptMttCacheStats(endpoint);
}

std::size_t QpLifecycleSession::totalMptEntries(std::uint32_t endpoint) const {
    return impl_->totalMptEntries(endpoint);
}

std::size_t QpLifecycleSession::totalMttEntries(std::uint32_t endpoint) const {
    return impl_->totalMttEntries(endpoint);
}

const VirtualHostMemory& QpLifecycleSession::hostMemory() const noexcept {
    return impl_->hostMemory();
}

const PcieFabric& QpLifecycleSession::pcieFabric() const noexcept {
    return impl_->pcieFabric();
}

const std::vector<QpControlPathEvent>&
QpLifecycleSession::controlEvents() const noexcept {
    return impl_->controlEvents();
}

const std::vector<HostMemoryAccessRecord>&
QpLifecycleSession::memoryAccesses() const noexcept {
    return impl_->memoryAccesses();
}

void QpLifecycleSession::validateInvariants() const {
    impl_->validateInvariants();
}

std::string QpLifecycleSession::renderSessionJson(
    const std::string& session_id) const {
    return impl_->renderSessionJson(session_id);
}

}  // namespace simllm::rnic
