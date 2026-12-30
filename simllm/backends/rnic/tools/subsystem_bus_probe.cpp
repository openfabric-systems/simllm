// Study probe for BACK-53 (rnic_subsystem_bus_v1). Executes exact oracles
// E1..E6, behavioral relations B1..B6, timing/hash neutrality G3, event
// bijection G5, and refusal controls R01..R10 against simllm::rnic and emits
// one deterministic JSON payload to stdout.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "simllm/rnic/host_memory.h"
#include "simllm/rnic/network_port.h"
#include "simllm/rnic/pcie_fabric.h"
#include "simllm/rnic/rnic_device.h"
#include "simllm/rnic/rnic_subsystem_bus.h"
#include "simllm/rnic/session_record.h"

namespace {

using namespace simllm::rnic;

constexpr std::uint64_t kPsPerSec = 1000000000000ULL;

std::string jsonEscape(const std::string& raw) {
    std::ostringstream out;
    out << '"';
    for (unsigned char ch : raw) {
        switch (ch) {
        case '"':
            out << "\\\"";
            break;
        case '\\':
            out << "\\\\";
            break;
        case '\n':
            out << "\\n";
            break;
        case '\r':
            out << "\\r";
            break;
        case '\t':
            out << "\\t";
            break;
        default:
            if (ch < 0x20U) {
                out << "\\u00" << std::hex << std::setw(2)
                    << std::setfill('0') << static_cast<unsigned>(ch)
                    << std::dec;
            } else {
                out << static_cast<char>(ch);
            }
            break;
        }
    }
    out << '"';
    return out.str();
}

void writeFile(const std::filesystem::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("failed to write bus event JSON artifact");
    }
    out << bytes;
}

class WirePacketPort final : public NetworkPort {
public:
    explicit WirePacketPort(
        std::uint64_t link_bps = 100000000000ULL,
        Picoseconds one_way_ps = 500000ULL)
        : link_bps_(link_bps), one_way_ps_(one_way_ps) {}

    NetworkPortCapabilities capabilities() const noexcept override {
        NetworkPortCapabilities caps;
        caps.abi_version = kNetworkPortAbiVersionV2;
        caps.packet_attempt_events = true;
        caps.ecn_cnp_events = true;
        caps.policy_update_events = true;
        caps.pfc_events = true;
        return caps;
    }

    NetworkSubmitResult trySubmit(
        const NetworkTxDescriptor& descriptor,
        Picoseconds now_ps) override {
        const NetworkToken token = next_token_++;
        const std::uint64_t wire_bytes = descriptor.payload_bytes + 64ULL;
        const Picoseconds start = std::max(now_ps, free_at_ps_);
        const std::uint64_t num = wire_bytes * 8ULL * kPsPerSec + rem_;
        rem_ = num % link_bps_;
        const Picoseconds ser_ps = num / link_bps_;
        const Picoseconds tx_done = start + ser_ps;
        free_at_ps_ = tx_done;

        auto enqueue = [&](NetworkEventKind kind, Picoseconds at_ps) {
            NetworkEvent ev;
            ev.abi_version = kNetworkPortAbiVersionV2;
            ev.scope = NetworkEventScope::PacketAttempt;
            ev.kind = kind;
            ev.token = token;
            ev.parent_token = token;
            ev.wqe_id = descriptor.wqe_id;
            ev.event_time_ps = at_ps;
            ev.payload_bytes = descriptor.payload_bytes;
            ev.wire_bytes = wire_bytes;
            ev.packet_kind = NetworkPacketKind::Data;
            pending_.emplace(std::make_pair(at_ps, seq_++), ev);
        };
        enqueue(NetworkEventKind::PacketTxFinished, tx_done);
        enqueue(NetworkEventKind::PacketRxArrived, tx_done + one_way_ps_);
        enqueue(NetworkEventKind::Delivered, tx_done + 2ULL * one_way_ps_);
        return NetworkSubmitResult::accepted(token);
    }

    std::optional<Picoseconds> nextEventTime() const {
        if (pending_.empty()) {
            return std::nullopt;
        }
        return pending_.begin()->first.first;
    }

    std::vector<NetworkEvent> takeDue(Picoseconds now_ps) {
        std::vector<NetworkEvent> out;
        while (!pending_.empty() && pending_.begin()->first.first <= now_ps) {
            out.push_back(pending_.begin()->second);
            pending_.erase(pending_.begin());
        }
        return out;
    }

private:
    std::uint64_t link_bps_;
    Picoseconds one_way_ps_;
    Picoseconds free_at_ps_{0};
    std::uint64_t rem_{0};
    NetworkToken next_token_{1};
    std::uint64_t seq_{1};
    std::map<std::pair<Picoseconds, std::uint64_t>, NetworkEvent> pending_;
};

HostMemoryAllocation makeAlloc(
    std::uint64_t allocation_id,
    std::uint64_t device_owner_id,
    HostMemoryObjectKind object_kind,
    HostMemoryOwnerKind owner_kind,
    std::uint64_t owner_id,
    std::uint64_t slot,
    std::size_t page_count,
    std::uint64_t length_bytes,
    std::optional<std::uint32_t> mkey = std::nullopt) {
    constexpr std::uint64_t page_bytes = 4096ULL;
    HostMemoryAllocation alloc;
    alloc.allocation_id = allocation_id;
    alloc.device_owner_id = device_owner_id;
    alloc.object_kind = object_kind;
    alloc.owner_kind = owner_kind;
    alloc.owner_id = owner_id;
    alloc.endpoint = PcieEndpointKind::HostPinnedMemory;
    alloc.path_id = 2;
    alloc.virtual_address = UINT64_C(0x100000000) + slot * 4ULL * page_bytes;
    alloc.length_bytes = length_bytes;
    alloc.pages.page_size_bytes = page_bytes;
    for (std::size_t p = 0; p < page_count; ++p) {
        alloc.pages.physical_page_addresses.push_back(
            UINT64_C(0x200000000) + (slot * 4ULL + p) * page_bytes);
    }
    alloc.mkey = mkey;
    return alloc;
}

RnicDeviceConfig makeTrackedHostMemConfig(
    std::uint32_t qpn = 19,
    std::uint64_t owner_id = 900,
    std::uint64_t alloc_base = 10,
    std::uint64_t slot_base = 1) {
    const std::uint64_t sq_id = 100ULL + qpn;
    const std::uint64_t rq_id = 200ULL + qpn;
    const std::uint64_t cq_id = 300ULL + qpn;
    const std::uint32_t mkey = 70U + qpn;
    RnicDeviceConfig cfg;
    cfg.identity.qpn = qpn;
    cfg.identity.policy_context_token = 1000ULL + qpn;
    cfg.work_queue.sq_id = sq_id;
    cfg.work_queue.cq_id = cq_id;
    cfg.work_queue.source = 7;
    cfg.work_queue.qpn = qpn;
    cfg.work_queue.policy_context_token = 1000ULL + qpn;
    cfg.work_queue.sq_depth = 16;
    cfg.work_queue.cq_depth = 16;
    cfg.dma.enabled = true;
    cfg.host_memory.enabled = true;
    cfg.host_memory.device_owner_id = owner_id;
    cfg.host_memory.work_queue.qpc_icm_allocation_id = alloc_base + 1;
    cfg.host_memory.work_queue.sq_ring_allocation_id = alloc_base + 2;
    cfg.host_memory.work_queue.rq_ring_allocation_id = alloc_base + 3;
    cfg.host_memory.work_queue.cq_ring_allocation_id = alloc_base + 4;
    cfg.host_memory.work_queue.doorbell_record_allocation_id = alloc_base + 5;
    cfg.host_memory.allocations = {
        makeAlloc(
            alloc_base + 1,
            owner_id,
            HostMemoryObjectKind::QpcIcm,
            HostMemoryOwnerKind::QueuePair,
            qpn,
            slot_base + 0,
            1,
            256),
        makeAlloc(
            alloc_base + 2,
            owner_id,
            HostMemoryObjectKind::SqRing,
            HostMemoryOwnerKind::SendQueue,
            sq_id,
            slot_base + 1,
            1,
            16 * 64),
        makeAlloc(
            alloc_base + 3,
            owner_id,
            HostMemoryObjectKind::RqRing,
            HostMemoryOwnerKind::ReceiveQueue,
            rq_id,
            slot_base + 2,
            1,
            16 * 64),
        makeAlloc(
            alloc_base + 4,
            owner_id,
            HostMemoryObjectKind::CqRing,
            HostMemoryOwnerKind::CompletionQueue,
            cq_id,
            slot_base + 3,
            1,
            16 * 64),
        makeAlloc(
            alloc_base + 5,
            owner_id,
            HostMemoryObjectKind::DoorbellRecord,
            HostMemoryOwnerKind::SendQueue,
            sq_id,
            slot_base + 4,
            1,
            4),
        makeAlloc(
            alloc_base + 6,
            owner_id,
            HostMemoryObjectKind::DataRegion,
            HostMemoryOwnerKind::MemoryRegion,
            mkey,
            slot_base + 5,
            2,
            8192,
            mkey),
    };
    return cfg;
}

Picoseconds drainInertDevice(RnicDevice& device, Picoseconds start_ps = 0) {
    Picoseconds now_ps = start_ps;
    for (;;) {
        device.progress(now_ps);
        const auto next = device.nextEventTime();
        if (!next.has_value()) {
            break;
        }
        now_ps = *next;
    }
    device.pollCompletionQueue(64, now_ps);
    device.validateInvariants();
    return now_ps;
}

bool verifyEventBijection(const RnicSubsystemBus& bus) {
    try {
        bus.validateInvariants();
    } catch (...) {
        return false;
    }
    const auto& events = bus.events();
    if (bus.config().record_events
        && events.size() != bus.counters().crossings * 2ULL) {
        return false;
    }
    Picoseconds last_ps = 0;
    for (std::size_t idx = 0; idx < events.size(); idx += 2U) {
        if (idx + 1U >= events.size()) {
            return false;
        }
        const RnicBusEvent& e0 = events[idx];
        const RnicBusEvent& e1 = events[idx + 1U];
        if (e0.phase != RnicBusEventPhase::SignalEmitted
            || e1.phase != RnicBusEventPhase::SlotInvoked
            || e0.sequence != idx + 1U || e1.sequence != idx + 2U
            || e0.crossing_id != e1.crossing_id
            || e0.emission_id != e1.emission_id
            || e0.emitted_at_ps < last_ps
            || e0.delivered_at_ps != e0.emitted_at_ps
            || e1.delivered_at_ps != e0.emitted_at_ps
            || e0.arbitration_wait_ps != 0 || e0.service_delay_ps != 0
            || e1.arbitration_wait_ps != 0 || e1.service_delay_ps != 0) {
            return false;
        }
        last_ps = e0.emitted_at_ps;
    }
    return true;
}

std::string timelineDigest(const RnicDevice& dev) {
    std::ostringstream out;
    for (const WqeRecord& rec : dev.records()) {
        out << rec.wqe_id << ':' << rec.timeline.posted_at_ps << ':'
            << rec.timeline.doorbelled_at_ps.value_or(0) << ':'
            << rec.timeline.doorbell_seen_at_ps.value_or(0) << ':'
            << rec.timeline.wqe_fetch_begin_at_ps.value_or(0) << ':'
            << rec.timeline.wqe_fetch_end_at_ps.value_or(0) << ':'
            << rec.timeline.qpc_ready_at_ps.value_or(0) << ':'
            << rec.timeline.admitted_at_ps.value_or(0) << ':'
            << rec.timeline.network_accepted_at_ps.value_or(0) << ':'
            << rec.timeline.network_outcome_at_ps.value_or(0) << ':'
            << rec.timeline.first_packet_at_ps.value_or(0) << ':'
            << rec.timeline.last_packet_at_ps.value_or(0) << ':'
            << rec.timeline.transport_retired_at_ps.value_or(0) << ':'
            << rec.timeline.cqe_visible_at_ps.value_or(0) << ':'
            << rec.timeline.polled_at_ps.value_or(0) << ':'
            << rec.timeline.sq_reclaimed_at_ps.value_or(0) << ';';
    }
    return rnicSha256Hex(out.str());
}

struct RefusalProbeResult {
    std::string id;
    bool rejected{false};
    std::string message;
};

template <typename Expected, typename Callable>
RefusalProbeResult runRefusal(const char* id, Callable&& fn) {
    RefusalProbeResult res;
    res.id = id;
    try {
        fn();
        res.rejected = false;
        res.message = "unexpectedly succeeded";
    } catch (const Expected& ex) {
        res.rejected = true;
        res.message = ex.what();
    } catch (const std::exception& ex) {
        res.rejected = false;
        res.message = std::string("wrong exception type: ") + ex.what();
    }
    return res;
}

RnicBusVcSummary vcOf(const RnicSubsystemBus& bus, RnicBusVirtualChannel vc) {
    for (const RnicBusVcSummary& item : bus.vcSummaries()) {
        if (item.vc == vc) {
            return item;
        }
    }
    return RnicBusVcSummary{vc, 0, 0, 0, 0};
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::optional<std::filesystem::path> events_dir;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--events-dir" && i + 1 < argc) {
                events_dir = std::filesystem::path(argv[++i]);
                std::filesystem::create_directories(*events_dir);
            } else {
                std::cerr << "usage: simllm_rnic_subsystem_bus_probe "
                             "[--events-dir <dir>]\n";
                return 2;
            }
        }

        bool all_bijections_ok = true;

        // --- E1 + B1 + G3 (scalar) ---
        RnicDeviceConfig e1_cfg;
        e1_cfg.work_queue.doorbell_service_ps = 100;
        e1_cfg.work_queue.wqe_fetch_service_ps = 200;
        e1_cfg.work_queue.qpc_lookup_service_ps = 300;
        e1_cfg.work_queue.cqe_write_service_ps = 400;
        RnicDevice e1_dev(e1_cfg);
        WorkRequest e1_wr;
        e1_wr.wr_id = 1;
        e1_wr.payload_bytes = 4096;
        e1_dev.postSend(e1_wr, 1000);
        e1_dev.ringDoorbell(1000);
        const Picoseconds e1_done_ps = drainInertDevice(e1_dev, 1000);
        all_bijections_ok =
            all_bijections_ok && verifyEventBijection(e1_dev.subsystemBus());
        if (events_dir.has_value()) {
            writeFile(
                *events_dir / "e1_events.json",
                renderRnicBusEventsJson(e1_dev.subsystemBus()));
        }

        RnicDeviceConfig e1_quiet_cfg = e1_cfg;
        e1_quiet_cfg.bus.record_events = false;
        RnicDevice e1_quiet_dev(e1_quiet_cfg);
        e1_quiet_dev.postSend(e1_wr, 1000);
        e1_quiet_dev.ringDoorbell(1000);
        const Picoseconds e1_quiet_done_ps =
            drainInertDevice(e1_quiet_dev, 1000);

        RnicDeviceConfig e1_off_cfg = e1_cfg;
        e1_off_cfg.bus.enabled = false;
        RnicDevice e1_off_dev(e1_off_cfg);
        e1_off_dev.postSend(e1_wr, 1000);
        e1_off_dev.ringDoorbell(1000);
        const Picoseconds e1_off_done_ps = drainInertDevice(e1_off_dev, 1000);

        // B1: QPC enabled vs disabled on PCIe-DMA device (1 WQE).
        RnicDeviceConfig b1_on_cfg;
        b1_on_cfg.dma.enabled = true;
        b1_on_cfg.qpc.enabled = true;
        b1_on_cfg.work_queue.qpc_lookup_service_ps = 0;
        RnicDevice b1_on_dev(b1_on_cfg);
        b1_on_dev.postSend(e1_wr, 0);
        b1_on_dev.ringDoorbell(0);
        drainInertDevice(b1_on_dev, 0);
        all_bijections_ok =
            all_bijections_ok && verifyEventBijection(b1_on_dev.subsystemBus());

        RnicDeviceConfig b1_off_cfg = b1_on_cfg;
        b1_off_cfg.qpc.enabled = false;
        RnicDevice b1_off_dev(b1_off_cfg);
        b1_off_dev.postSend(e1_wr, 0);
        b1_off_dev.ringDoorbell(0);
        drainInertDevice(b1_off_dev, 0);
        all_bijections_ok = all_bijections_ok
            && verifyEventBijection(b1_off_dev.subsystemBus());

        // --- E2 (PCIe-DMA 2-WQE batch) ---
        RnicDeviceConfig e2_cfg;
        e2_cfg.dma.enabled = true;
        e2_cfg.work_queue.qpc_lookup_service_ps = 250;
        RnicDevice e2_dev(e2_cfg);
        for (std::uint64_t i = 1; i <= 2; ++i) {
            WorkRequest wr;
            wr.wr_id = i;
            wr.payload_bytes = 4096;
            e2_dev.postSend(wr, 0);
        }
        e2_dev.ringDoorbell(0);
        drainInertDevice(e2_dev, 0);
        all_bijections_ok =
            all_bijections_ok && verifyEventBijection(e2_dev.subsystemBus());
        if (events_dir.has_value()) {
            writeFile(
                *events_dir / "e2_events.json",
                renderRnicBusEventsJson(e2_dev.subsystemBus()));
        }

        // --- E3 + E6 + B2 + B3 + B6 + G3 (tracked host-memory) ---
        auto run_hostmem_cell = [&](std::uint64_t flit_bytes,
                                    bool enabled,
                                    bool record_events,
                                    bool dump_e3) {
            RnicDeviceConfig cfg = makeTrackedHostMemConfig();
            cfg.bus.flit_bytes = flit_bytes;
            cfg.bus.enabled = enabled;
            cfg.bus.record_events = record_events;
            auto dev = std::make_unique<RnicDevice>(cfg);
            WorkRequest wr;
            wr.wr_id = 1;
            wr.payload_bytes = 4096;
            wr.data_memory = WorkRequestDataMemory{
                kWorkRequestDataMemoryVersion, 16, 89, 0, 0};
            dev->postSend(wr, 0);
            dev->ringDoorbell(0);
            const Picoseconds done_ps = drainInertDevice(*dev, 0);
            if (enabled) {
                all_bijections_ok = all_bijections_ok
                    && verifyEventBijection(dev->subsystemBus());
            }
            if (dump_e3 && events_dir.has_value()) {
                writeFile(
                    *events_dir / "e3_events.json",
                    renderRnicBusEventsJson(dev->subsystemBus()));
            }
            return std::make_pair(std::move(dev), done_ps);
        };

        auto [e6_16_dev, e6_16_done_ps] =
            run_hostmem_cell(16ULL, true, true, false);
        auto [e3_dev, e3_done_ps] = run_hostmem_cell(32ULL, true, true, true);
        auto [e6_64_dev, e6_64_done_ps] =
            run_hostmem_cell(64ULL, true, true, false);
        auto [e3_quiet_dev, e3_quiet_done_ps] =
            run_hostmem_cell(32ULL, true, false, false);
        auto [e3_off_dev, e3_off_done_ps] =
            run_hostmem_cell(32ULL, false, false, false);

        const bool g3_scalar_ok = e1_done_ps == e1_quiet_done_ps
            && e1_done_ps == e1_off_done_ps
            && timelineDigest(e1_dev) == timelineDigest(e1_quiet_dev)
            && timelineDigest(e1_dev) == timelineDigest(e1_off_dev)
            && effectiveHardwareConfigSha256(e1_dev)
                == effectiveHardwareConfigSha256(e1_quiet_dev)
            && effectiveHardwareConfigSha256(e1_dev)
                == effectiveHardwareConfigSha256(e1_off_dev)
            && e1_dev.evidence().empty() && e1_quiet_dev.evidence().empty()
            && e1_off_dev.evidence().empty();

        const bool g3_hostmem_ok = e3_done_ps == e3_quiet_done_ps
            && e3_done_ps == e3_off_done_ps
            && timelineDigest(*e3_dev) == timelineDigest(*e3_quiet_dev)
            && timelineDigest(*e3_dev) == timelineDigest(*e3_off_dev)
            && effectiveHardwareConfigSha256(*e3_dev)
                == effectiveHardwareConfigSha256(*e3_quiet_dev)
            && effectiveHardwareConfigSha256(*e3_dev)
                == effectiveHardwareConfigSha256(*e3_off_dev)
            && e3_dev->evidence().empty() && e3_quiet_dev->evidence().empty()
            && e3_off_dev->evidence().empty();

        const bool b6_quiet_match = e3_quiet_dev->busEvents().empty()
            && e3_quiet_dev->subsystemBus().counters().crossings
                == e3_dev->subsystemBus().counters().crossings
            && e3_quiet_dev->subsystemBus().counters().injected_bytes
                == e3_dev->subsystemBus().counters().injected_bytes
            && e3_quiet_dev->subsystemBus().counters().injected_flits
                == e3_dev->subsystemBus().counters().injected_flits
            && e3_quiet_dev->subsystemBus().counters().link_flits
                == e3_dev->subsystemBus().counters().link_flits;

        // --- E4 + B4 (Packetized ABI-v2 + CC reaction + PFC) ---
        auto make_packetized_cfg = []() {
            RnicDeviceConfig cfg;
            cfg.network.enabled = true;
            cfg.network.abi_version = kNetworkPortAbiVersionV2;
            cfg.network.packetization.enabled = true;
            cfg.network.packetization.mtu_bytes = 4096;
            cfg.network.packetization.wire_header_bytes = 64;
            cfg.network.packetization.reaction.enabled = true;
            cfg.network.packetization.reaction.ceiling_bps = 100000000000ULL;
            cfg.network.packetization.reaction.floor_bps = 10000000000ULL;
            cfg.network.packetization.reaction.alpha_init_ppm = 500000ULL;
            cfg.network.packetization.reaction.alpha_gain_ppm = 62500ULL;
            cfg.network.packetization.reaction.alpha_update_ps = 55000000ULL;
            cfg.network.packetization.reaction.increase_step_bps =
                5000000000ULL;
            cfg.network.packetization.reaction.increase_interval_ps =
                55000000ULL;
            cfg.network.packetization.pfc_enabled = true;
            cfg.network.receive.enabled = true;
            cfg.network.receive.ingress_bytes = 65536;
            cfg.network.receive.drain_bps = 50000000000ULL;
            cfg.network.receive.notification.enabled = true;
            cfg.network.receive.notification.threshold_bytes = 1024;
            cfg.network.receive.notification.cnp_min_interval_ps = 1000000ULL;
            return cfg;
        };

        auto drain_packetized = [](RnicDevice& dev,
                                   WirePacketPort& wire,
                                   Picoseconds start_ps) {
            Picoseconds now_ps = start_ps;
            while (dev.occupiedSqEntries() != 0) {
                for (const NetworkEvent& ev : wire.takeDue(now_ps)) {
                    dev.onNetworkEvent(ev);
                }
                dev.progress(now_ps);
                dev.pollCompletionQueue(16, now_ps);
                if (dev.occupiedSqEntries() == 0) {
                    break;
                }
                std::optional<Picoseconds> next = wire.nextEventTime();
                const auto dev_next = dev.nextEventTime();
                if (dev_next.has_value()
                    && (!next.has_value() || *dev_next < *next)) {
                    next = dev_next;
                }
                if (!next.has_value()) {
                    break;
                }
                now_ps = std::max(now_ps, *next);
            }
            dev.validateInvariants();
            return now_ps;
        };

        // E4 cell.
        WirePacketPort e4_wire;
        RnicDeviceAttachments e4_att;
        e4_att.network_port = &e4_wire;
        RnicDevice e4_dev(make_packetized_cfg(), std::move(e4_att));
        WorkRequest e4_wr;
        e4_wr.wr_id = 1;
        e4_wr.payload_bytes = 12288;
        e4_dev.postSend(e4_wr, 0);
        e4_dev.ringDoorbell(0);
        e4_dev.progress(0);

        RnicRxPacket rx_pkt;
        rx_pkt.qpn = 1;
        rx_pkt.source = 2;
        rx_pkt.psn = 0;
        rx_pkt.payload_bytes = 4096;
        rx_pkt.wire_bytes = 4160;
        e4_dev.onReceivedPacket(rx_pkt, 100);

        NetworkEvent cnp_ev;
        cnp_ev.abi_version = kNetworkPortAbiVersionV2;
        cnp_ev.scope = NetworkEventScope::TransportControl;
        cnp_ev.kind = NetworkEventKind::CnpReceived;
        cnp_ev.event_time_ps = 200;
        e4_dev.onNetworkEvent(cnp_ev);

        NetworkEvent rate_ev;
        rate_ev.abi_version = kNetworkPortAbiVersionV2;
        rate_ev.scope = NetworkEventScope::TransportControl;
        rate_ev.kind = NetworkEventKind::RateUpdated;
        rate_ev.has_effective_rate = true;
        rate_ev.effective_rate_bps = 80000000000ULL;
        rate_ev.event_time_ps = 300;
        e4_dev.onNetworkEvent(rate_ev);

        NetworkEvent pause_ev;
        pause_ev.abi_version = kNetworkPortAbiVersionV2;
        pause_ev.scope = NetworkEventScope::TransportControl;
        pause_ev.kind = NetworkEventKind::PfcPaused;
        pause_ev.has_pause_duration = true;
        pause_ev.pause_duration_ps = 500;
        pause_ev.event_time_ps = 400;
        e4_dev.onNetworkEvent(pause_ev);

        NetworkEvent resume_ev;
        resume_ev.abi_version = kNetworkPortAbiVersionV2;
        resume_ev.scope = NetworkEventScope::TransportControl;
        resume_ev.kind = NetworkEventKind::PfcResumed;
        resume_ev.event_time_ps = 600;
        e4_dev.onNetworkEvent(resume_ev);

        const Picoseconds e4_jct_ps = drain_packetized(e4_dev, e4_wire, 600);
        all_bijections_ok =
            all_bijections_ok && verifyEventBijection(e4_dev.subsystemBus());
        if (events_dir.has_value()) {
            writeFile(
                *events_dir / "e4_events.json",
                renderRnicBusEventsJson(e4_dev.subsystemBus()));
        }

        // B4: Uncongested 4-packet WQE vs CNP + PFC paused 4-packet WQE (plus
        // disabled-bus timing check on the congested arm).
        WorkRequest b4_wr;
        b4_wr.wr_id = 1;
        b4_wr.payload_bytes = 16384;

        WirePacketPort b4_clean_wire;
        RnicDeviceAttachments b4_clean_att;
        b4_clean_att.network_port = &b4_clean_wire;
        RnicDevice b4_clean_dev(make_packetized_cfg(), std::move(b4_clean_att));
        b4_clean_dev.postSend(b4_wr, 0);
        b4_clean_dev.ringDoorbell(0);
        const Picoseconds b4_clean_jct_ps =
            drain_packetized(b4_clean_dev, b4_clean_wire, 0);
        all_bijections_ok = all_bijections_ok
            && verifyEventBijection(b4_clean_dev.subsystemBus());

        auto run_b4_congested = [&](bool bus_enabled) {
            WirePacketPort wire;
            RnicDeviceConfig cfg = make_packetized_cfg();
            cfg.bus.enabled = bus_enabled;
            RnicDeviceAttachments att;
            att.network_port = &wire;
            auto dev = std::make_unique<RnicDevice>(cfg, std::move(att));
            dev->postSend(b4_wr, 0);
            dev->ringDoorbell(0);
            dev->progress(0);

            NetworkEvent c1 = cnp_ev;
            c1.event_time_ps = 50;
            dev->onNetworkEvent(c1);
            NetworkEvent c2 = cnp_ev;
            c2.event_time_ps = 100;
            dev->onNetworkEvent(c2);

            NetworkEvent p1 = pause_ev;
            p1.event_time_ps = 150;
            p1.pause_duration_ps = 800000ULL;
            dev->onNetworkEvent(p1);

            const Picoseconds jct_ps = drain_packetized(*dev, wire, 150);
            if (bus_enabled) {
                all_bijections_ok = all_bijections_ok
                    && verifyEventBijection(dev->subsystemBus());
            }
            return std::make_pair(std::move(dev), jct_ps);
        };
        auto [b4_cong_dev, b4_cong_jct_ps] = run_b4_congested(true);
        auto [b4_cong_off_dev, b4_cong_off_jct_ps] = run_b4_congested(false);

        // --- E5 (Qt signal-slot 1-to-3 fan-out + 2-to-1 fan-in on 3x2 mesh) ---
        RnicSubsystemBusConfig e5_cfg;
        e5_cfg.mesh_cols = 3;
        e5_cfg.mesh_rows = 2;
        e5_cfg.flit_bytes = 32;
        RnicSubsystemBus e5_bus(e5_cfg);
        e5_bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "bcast", 0, 0});
        e5_bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "sub_a", 1, 0});
        e5_bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "sub_b", 2, 0});
        e5_bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "sub_c", 2, 1});
        e5_bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "prod_0", 0, 1});
        e5_bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "prod_1", 1, 1});

        std::vector<std::string> e5_order;
        std::size_t e5_fanin_hits = 0;

        e5_bus.declareSignal(
            "custom:bcast",
            RnicSignalDecl{"epoch_sync", RnicBusMessageClass::DoorbellControl});
        e5_bus.declareSlot(
            "custom:sub_a",
            RnicSlotDecl{"on_epoch", RnicBusMessageClass::DoorbellControl},
            [&](const RnicBusPayload&) { e5_order.push_back("sub_a"); });
        e5_bus.declareSlot(
            "custom:sub_b",
            RnicSlotDecl{"on_epoch", RnicBusMessageClass::DoorbellControl},
            [&](const RnicBusPayload&) { e5_order.push_back("sub_b"); });
        e5_bus.declareSlot(
            "custom:sub_c",
            RnicSlotDecl{"on_epoch", RnicBusMessageClass::DoorbellControl},
            [&](const RnicBusPayload&) { e5_order.push_back("sub_c"); });

        e5_bus.declareSignal(
            "custom:prod_0",
            RnicSignalDecl{"done", RnicBusMessageClass::CompletionEvent});
        e5_bus.declareSignal(
            "custom:prod_1",
            RnicSignalDecl{"done", RnicBusMessageClass::CompletionEvent});
        e5_bus.declareSlot(
            "custom:sub_c",
            RnicSlotDecl{"on_done", RnicBusMessageClass::CompletionEvent},
            [&](const RnicBusPayload&) { ++e5_fanin_hits; });

        e5_bus.connect(
            "custom:bcast",
            "epoch_sync",
            "custom:sub_a",
            "on_epoch",
            RnicBusVirtualChannel::Vc0Control);
        e5_bus.connect(
            "custom:bcast",
            "epoch_sync",
            "custom:sub_b",
            "on_epoch",
            RnicBusVirtualChannel::Vc0Control);
        e5_bus.connect(
            "custom:bcast",
            "epoch_sync",
            "custom:sub_c",
            "on_epoch",
            RnicBusVirtualChannel::Vc0Control);
        e5_bus.connect(
            "custom:prod_0",
            "done",
            "custom:sub_c",
            "on_done",
            RnicBusVirtualChannel::Vc3Completion);
        e5_bus.connect(
            "custom:prod_1",
            "done",
            "custom:sub_c",
            "on_done",
            RnicBusVirtualChannel::Vc3Completion);
        e5_bus.seal();

        e5_bus.emitSignal(
            100,
            "custom:bcast",
            "epoch_sync",
            RnicBusPayload{1, 0, 1, 0, 64ULL, "sync"});
        e5_bus.emitSignal(
            200,
            "custom:prod_0",
            "done",
            RnicBusPayload{1, 1, 1, 0, 32ULL, "p0"});
        e5_bus.emitSignal(
            300,
            "custom:prod_1",
            "done",
            RnicBusPayload{1, 2, 1, 0, 32ULL, "p1"});
        all_bijections_ok = all_bijections_ok && verifyEventBijection(e5_bus);
        if (events_dir.has_value()) {
            writeFile(
                *events_dir / "e5_events.json",
                renderRnicBusEventsJson(e5_bus));
        }

        // --- B5 (Shared multi-QP subsystem bus + shared PCIe fabric) ---
        auto shared_fabric =
            std::make_shared<PcieFabric>(defaultPcieFabricConfig());
        auto shared_bus = std::make_shared<RnicSubsystemBus>();
        RnicDeviceConfig qp1_cfg = makeTrackedHostMemConfig(1, 901, 10, 1);
        qp1_cfg.dma.shared_ordering_domain_namespace = 11;
        RnicDeviceAttachments qp1_att;
        qp1_att.shared_pcie_fabric = shared_fabric;
        qp1_att.shared_subsystem_bus = shared_bus;
        RnicDevice qp1(qp1_cfg, std::move(qp1_att));

        RnicDeviceConfig qp2_cfg = makeTrackedHostMemConfig(2, 902, 110, 20);
        qp2_cfg.dma.shared_ordering_domain_namespace = 12;
        RnicDeviceAttachments qp2_att;
        qp2_att.shared_pcie_fabric = shared_fabric;
        qp2_att.shared_subsystem_bus = shared_bus;
        RnicDevice qp2(qp2_cfg, std::move(qp2_att));
        shared_bus->seal();

        WorkRequest wr1;
        wr1.wr_id = 1;
        wr1.payload_bytes = 4096;
        wr1.data_memory =
            WorkRequestDataMemory{kWorkRequestDataMemoryVersion, 16, 71, 0, 0};
        qp1.postSend(wr1, 0);
        qp1.ringDoorbell(0);

        WorkRequest wr2;
        wr2.wr_id = 1;
        wr2.payload_bytes = 4096;
        wr2.data_memory =
            WorkRequestDataMemory{kWorkRequestDataMemoryVersion, 116, 72, 0, 0};
        qp2.postSend(wr2, 0);
        qp2.ringDoorbell(0);

        Picoseconds b5_now_ps = 0;
        for (;;) {
            qp1.progress(b5_now_ps);
            qp2.progress(b5_now_ps);
            auto n1 = qp1.nextEventTime();
            auto n2 = qp2.nextEventTime();
            std::optional<Picoseconds> next;
            if (n1.has_value() && n2.has_value()) {
                next = std::min(*n1, *n2);
            } else if (n1.has_value()) {
                next = n1;
            } else {
                next = n2;
            }
            if (!next.has_value()) {
                break;
            }
            b5_now_ps = *next;
        }
        qp1.pollCompletionQueue(16, b5_now_ps);
        qp2.pollCompletionQueue(16, b5_now_ps);
        qp1.validateInvariants();
        qp2.validateInvariants();
        all_bijections_ok =
            all_bijections_ok && verifyEventBijection(*shared_bus);
        if (events_dir.has_value()) {
            writeFile(
                *events_dir / "b5_shared_events.json",
                renderRnicBusEventsJson(*shared_bus));
        }

        std::size_t qp1_events = 0;
        std::size_t qp2_events = 0;
        std::size_t qp_alternations = 0;
        std::uint32_t last_qpn = 0;
        for (const RnicBusEvent& ev : shared_bus->events()) {
            if (ev.payload.qpn == 1) {
                ++qp1_events;
            } else if (ev.payload.qpn == 2) {
                ++qp2_events;
            }
            if (last_qpn != 0 && ev.payload.qpn != last_qpn) {
                ++qp_alternations;
            }
            last_qpn = ev.payload.qpn;
        }

        // --- Refusal Controls R01..R10 ---
        std::vector<RefusalProbeResult> refusals;
        refusals.push_back(runRefusal<std::invalid_argument>(
            "R01_unsupported_bus_config_version_rejected", [] {
                RnicSubsystemBusConfig cfg;
                cfg.version = 2;
                RnicSubsystemBus bus(cfg);
            }));
        refusals.push_back(runRefusal<std::invalid_argument>(
            "R02_zero_mesh_dimension_or_zero_flit_bytes_rejected", [] {
                RnicSubsystemBusConfig cfg;
                cfg.flit_bytes = 0;
                RnicSubsystemBus bus(cfg);
            }));
        refusals.push_back(runRefusal<std::invalid_argument>(
            "R03_nonzero_arbitration_or_timing_surcharge_field_rejected", [] {
                RnicSubsystemBusConfig cfg;
                cfg.arbitration_surcharge_ps = 10;
                RnicSubsystemBus bus(cfg);
            }));
        refusals.push_back(runRefusal<std::invalid_argument>(
            "R04_duplicate_endpoint_signal_or_slot_declaration_rejected", [] {
                RnicSubsystemBus bus;
                bus.registerEndpoint(RnicSubsystemEndpoint{
                    RnicSubsystemKind::QueueCore, "0", 0, 0});
                bus.declareSignal(
                    "queue_core:0",
                    RnicSignalDecl{"s", RnicBusMessageClass::QpcContext});
                bus.declareSignal(
                    "queue_core:0",
                    RnicSignalDecl{"s", RnicBusMessageClass::QpcContext});
            }));
        refusals.push_back(runRefusal<std::invalid_argument>(
            "R05_out_of_bounds_noc_tile_coordinate_rejected", [] {
                RnicSubsystemBus bus;
                bus.registerEndpoint(RnicSubsystemEndpoint{
                    RnicSubsystemKind::Custom, "oob", 4, 1});
            }));
        refusals.push_back(runRefusal<std::invalid_argument>(
            "R06_connect_with_undeclared_endpoint_signal_or_slot_rejected",
            [] {
                RnicSubsystemBus bus;
                bus.registerEndpoint(RnicSubsystemEndpoint{
                    RnicSubsystemKind::QueueCore, "0", 0, 0});
                bus.registerEndpoint(RnicSubsystemEndpoint{
                    RnicSubsystemKind::QpcManagement, "0", 0, 1});
                bus.declareSignal(
                    "queue_core:0",
                    RnicSignalDecl{"s", RnicBusMessageClass::QpcContext});
                bus.connect(
                    "queue_core:0",
                    "s",
                    "qpc_management:0",
                    "missing_slot",
                    RnicBusVirtualChannel::Vc1Context);
            }));
        refusals.push_back(runRefusal<std::invalid_argument>(
            "R07_connect_with_mismatched_signal_and_slot_message_class_rejected",
            [] {
                RnicSubsystemBus bus;
                bus.registerEndpoint(RnicSubsystemEndpoint{
                    RnicSubsystemKind::QueueCore, "0", 0, 0});
                bus.registerEndpoint(RnicSubsystemEndpoint{
                    RnicSubsystemKind::QpcManagement, "0", 0, 1});
                bus.declareSignal(
                    "queue_core:0",
                    RnicSignalDecl{"s", RnicBusMessageClass::QpcContext});
                bus.declareSlot(
                    "qpc_management:0",
                    RnicSlotDecl{"slot", RnicBusMessageClass::DmaTransaction});
                bus.connect(
                    "queue_core:0",
                    "s",
                    "qpc_management:0",
                    "slot",
                    RnicBusVirtualChannel::Vc1Context);
            }));
        refusals.push_back(runRefusal<std::invalid_argument>(
            "R08_duplicate_signal_to_slot_connection_rejected", [] {
                RnicSubsystemBus bus;
                bus.registerEndpoint(RnicSubsystemEndpoint{
                    RnicSubsystemKind::QueueCore, "0", 0, 0});
                bus.registerEndpoint(RnicSubsystemEndpoint{
                    RnicSubsystemKind::QpcManagement, "0", 0, 1});
                bus.declareSignal(
                    "queue_core:0",
                    RnicSignalDecl{"s", RnicBusMessageClass::QpcContext});
                bus.declareSlot(
                    "qpc_management:0",
                    RnicSlotDecl{"slot", RnicBusMessageClass::QpcContext});
                bus.connect(
                    "queue_core:0",
                    "s",
                    "qpc_management:0",
                    "slot",
                    RnicBusVirtualChannel::Vc1Context);
                bus.connect(
                    "queue_core:0",
                    "s",
                    "qpc_management:0",
                    "slot",
                    RnicBusVirtualChannel::Vc1Context);
            }));
        refusals.push_back(runRefusal<std::logic_error>(
            "R09_register_or_connect_after_seal_rejected", [] {
                RnicSubsystemBus bus;
                bus.registerEndpoint(RnicSubsystemEndpoint{
                    RnicSubsystemKind::QueueCore, "0", 0, 0});
                bus.seal();
                bus.registerEndpoint(RnicSubsystemEndpoint{
                    RnicSubsystemKind::QpcManagement, "0", 0, 1});
            }));
        refusals.push_back(runRefusal<std::logic_error>(
            "R10_emit_before_seal_or_on_disabled_bus_rejected", [] {
                RnicSubsystemBus bus;
                bus.registerEndpoint(RnicSubsystemEndpoint{
                    RnicSubsystemKind::QueueCore, "0", 0, 0});
                bus.declareSignal(
                    "queue_core:0",
                    RnicSignalDecl{"s", RnicBusMessageClass::QpcContext});
                bus.emitSignal(0, "queue_core:0", "s", RnicBusPayload{});
            }));

        const RnicBusVcSummary e4_vc0 =
            vcOf(e4_dev.subsystemBus(), RnicBusVirtualChannel::Vc0Control);
        const RnicBusVcSummary b1_on_vc1 =
            vcOf(b1_on_dev.subsystemBus(), RnicBusVirtualChannel::Vc1Context);
        const RnicBusVcSummary b1_off_vc1 =
            vcOf(b1_off_dev.subsystemBus(), RnicBusVirtualChannel::Vc1Context);
        const RnicBusVcSummary b1_on_vc2 =
            vcOf(b1_on_dev.subsystemBus(), RnicBusVirtualChannel::Vc2Dma);
        const RnicBusVcSummary b1_off_vc2 =
            vcOf(b1_off_dev.subsystemBus(), RnicBusVirtualChannel::Vc2Dma);
        const RnicBusVcSummary b1_on_vc3 = vcOf(
            b1_on_dev.subsystemBus(), RnicBusVirtualChannel::Vc3Completion);
        const RnicBusVcSummary b1_off_vc3 = vcOf(
            b1_off_dev.subsystemBus(), RnicBusVirtualChannel::Vc3Completion);

        std::ostringstream out;
        out << "{\"b1_qpc_toggle\":{"
            << "\"qpc_off_crossings\":"
            << b1_off_dev.subsystemBus().counters().crossings
            << ",\"qpc_off_vc1_crossings\":" << b1_off_vc1.crossings
            << ",\"qpc_off_vc2_flits\":" << b1_off_vc2.injected_flits
            << ",\"qpc_off_vc3_flits\":" << b1_off_vc3.injected_flits
            << ",\"qpc_on_crossings\":"
            << b1_on_dev.subsystemBus().counters().crossings
            << ",\"qpc_on_vc1_crossings\":" << b1_on_vc1.crossings
            << ",\"qpc_on_vc2_flits\":" << b1_on_vc2.injected_flits
            << ",\"qpc_on_vc3_flits\":" << b1_on_vc3.injected_flits << "}"
            << ",\"b2_progression\":{"
            << "\"hostmem_1wqe_crossings\":"
            << e3_dev->subsystemBus().counters().crossings
            << ",\"hostmem_1wqe_link_flits\":"
            << e3_dev->subsystemBus().counters().link_flits
            << ",\"pcie_dma_1wqe_crossings\":"
            << b1_on_dev.subsystemBus().counters().crossings
            << ",\"pcie_dma_1wqe_link_flits\":"
            << b1_on_dev.subsystemBus().counters().link_flits
            << ",\"scalar_1wqe_crossings\":"
            << e1_dev.subsystemBus().counters().crossings
            << ",\"scalar_1wqe_link_flits\":"
            << e1_dev.subsystemBus().counters().link_flits << "}"
            << ",\"b4_cca_control\":{"
            << "\"clean_jct_ps\":" << b4_clean_jct_ps
            << ",\"congested_bus_off_jct_ps\":" << b4_cong_off_jct_ps
            << ",\"congested_jct_ps\":" << b4_cong_jct_ps
            << ",\"congested_vc0_crossings\":"
            << vcOf(
                   b4_cong_dev->subsystemBus(),
                   RnicBusVirtualChannel::Vc0Control)
                   .crossings
            << ",\"rate_cuts\":" << b4_cong_dev->txPipeline()->counters().rate_cuts
            << "}"
            << ",\"b5_shared_multi_qp\":{"
            << "\"crossings\":" << shared_bus->counters().crossings
            << ",\"events\":" << shared_bus->events().size()
            << ",\"link_flits\":" << shared_bus->counters().link_flits
            << ",\"qp1_events\":" << qp1_events
            << ",\"qp2_events\":" << qp2_events
            << ",\"qp_alternations\":" << qp_alternations << "}"
            << ",\"b6_quiet_mode\":{"
            << "\"counters_match\":" << (b6_quiet_match ? "true" : "false")
            << ",\"quiet_retained_events\":" << e3_quiet_dev->busEvents().size()
            << "}"
            << ",\"e1_scalar\":{"
            << "\"active_connections\":"
            << e1_dev.subsystemBus().connections().size()
            << ",\"crossings\":" << e1_dev.subsystemBus().counters().crossings
            << ",\"events\":" << e1_dev.busEvents().size()
            << ",\"injected_bytes\":"
            << e1_dev.subsystemBus().counters().injected_bytes
            << ",\"injected_flits\":"
            << e1_dev.subsystemBus().counters().injected_flits
            << ",\"link_flits\":"
            << e1_dev.subsystemBus().counters().link_flits << "}"
            << ",\"e2_pcie_dma\":{"
            << "\"active_connections\":"
            << e2_dev.subsystemBus().connections().size()
            << ",\"crossings\":" << e2_dev.subsystemBus().counters().crossings
            << ",\"events\":" << e2_dev.busEvents().size()
            << ",\"injected_bytes\":"
            << e2_dev.subsystemBus().counters().injected_bytes
            << ",\"injected_flits\":"
            << e2_dev.subsystemBus().counters().injected_flits
            << ",\"link_flits\":"
            << e2_dev.subsystemBus().counters().link_flits << "}"
            << ",\"e3_tracked_hostmem\":{"
            << "\"active_connections\":"
            << e3_dev->subsystemBus().connections().size()
            << ",\"crossings\":" << e3_dev->subsystemBus().counters().crossings
            << ",\"events\":" << e3_dev->busEvents().size()
            << ",\"injected_bytes\":"
            << e3_dev->subsystemBus().counters().injected_bytes
            << ",\"injected_flits\":"
            << e3_dev->subsystemBus().counters().injected_flits
            << ",\"link_flits\":"
            << e3_dev->subsystemBus().counters().link_flits << "}"
            << ",\"e4_packetized_cca\":{"
            << "\"crossings\":" << e4_dev.subsystemBus().counters().crossings
            << ",\"events\":" << e4_dev.busEvents().size()
            << ",\"injected_flits\":"
            << e4_dev.subsystemBus().counters().injected_flits
            << ",\"jct_ps\":" << e4_jct_ps
            << ",\"link_flits\":"
            << e4_dev.subsystemBus().counters().link_flits
            << ",\"vc0_control_crossings\":" << e4_vc0.crossings
            << ",\"vc0_control_flits\":" << e4_vc0.injected_flits
            << ",\"vc0_control_link_flits\":" << e4_vc0.link_flits << "}"
            << ",\"e5_fanout_fanin\":{"
            << "\"crossings\":" << e5_bus.counters().crossings
            << ",\"distinct_emissions\":" << e5_bus.counters().emissions
            << ",\"events\":" << e5_bus.events().size()
            << ",\"fanin_slot_invocations\":" << e5_fanin_hits
            << ",\"fanout_slot_order\":[";
        for (std::size_t idx = 0; idx < e5_order.size(); ++idx) {
            if (idx != 0) {
                out << ',';
            }
            out << jsonEscape(e5_order[idx]);
        }
        out << "],\"injected_bytes\":" << e5_bus.counters().injected_bytes
            << ",\"injected_flits\":" << e5_bus.counters().injected_flits
            << ",\"link_flits\":" << e5_bus.counters().link_flits << "}"
            << ",\"e6_flit_ladder\":{"
            << "\"16\":{\"crossings\":"
            << e6_16_dev->subsystemBus().counters().crossings
            << ",\"done_ps\":" << e6_16_done_ps
            << ",\"injected_bytes\":"
            << e6_16_dev->subsystemBus().counters().injected_bytes
            << ",\"injected_flits\":"
            << e6_16_dev->subsystemBus().counters().injected_flits
            << ",\"link_flits\":"
            << e6_16_dev->subsystemBus().counters().link_flits << "}"
            << ",\"32\":{\"crossings\":"
            << e3_dev->subsystemBus().counters().crossings
            << ",\"done_ps\":" << e3_done_ps
            << ",\"injected_bytes\":"
            << e3_dev->subsystemBus().counters().injected_bytes
            << ",\"injected_flits\":"
            << e3_dev->subsystemBus().counters().injected_flits
            << ",\"link_flits\":"
            << e3_dev->subsystemBus().counters().link_flits << "}"
            << ",\"64\":{\"crossings\":"
            << e6_64_dev->subsystemBus().counters().crossings
            << ",\"done_ps\":" << e6_64_done_ps
            << ",\"injected_bytes\":"
            << e6_64_dev->subsystemBus().counters().injected_bytes
            << ",\"injected_flits\":"
            << e6_64_dev->subsystemBus().counters().injected_flits
            << ",\"link_flits\":"
            << e6_64_dev->subsystemBus().counters().link_flits << "}}"
            << ",\"g3_neutrality\":{"
            << "\"hostmem_neutral\":" << (g3_hostmem_ok ? "true" : "false")
            << ",\"packetized_congested_neutral\":"
            << (b4_cong_jct_ps == b4_cong_off_jct_ps ? "true" : "false")
            << ",\"scalar_neutral\":" << (g3_scalar_ok ? "true" : "false") << "}"
            << ",\"g5_bijection_all_ok\":"
            << (all_bijections_ok ? "true" : "false")
            << ",\"refusals\":[";
        for (std::size_t idx = 0; idx < refusals.size(); ++idx) {
            if (idx != 0) {
                out << ',';
            }
            out << "{\"id\":" << jsonEscape(refusals[idx].id)
                << ",\"message\":" << jsonEscape(refusals[idx].message)
                << ",\"rejected\":"
                << (refusals[idx].rejected ? "true" : "false") << "}";
        }
        out << "]}\n";
        std::cout << out.str();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "simllm_rnic_subsystem_bus_probe failed: " << error.what()
                  << '\n';
        return 1;
    }
}
