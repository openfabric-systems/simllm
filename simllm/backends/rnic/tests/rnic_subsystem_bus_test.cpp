#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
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

class TestRunner {
public:
    void check(bool condition, const std::string& message) {
        if (!condition) {
            ++failures_;
            std::cerr << "FAIL: " << message << '\n';
        }
    }

    template <typename Expected, typename Callable>
    void expectThrow(Callable&& callable, const std::string& message) {
        try {
            callable();
            check(false, message);
        } catch (const Expected&) {
            check(true, message);
        } catch (const std::exception& error) {
            check(false, message + "; wrong exception: " + error.what());
        }
    }

    int failures() const noexcept { return failures_; }

private:
    int failures_{0};
};

class WirePacketPort final : public NetworkPort {
public:
    struct Pending {
        Picoseconds when_ps{0};
        NetworkEvent event;
    };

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

        auto make_ev = [&](NetworkEventKind kind, Picoseconds at_ps) {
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
        make_ev(NetworkEventKind::PacketTxFinished, tx_done);
        make_ev(NetworkEventKind::PacketRxArrived, tx_done + one_way_ps_);
        make_ev(NetworkEventKind::Delivered, tx_done + 2ULL * one_way_ps_);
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

void testRefusalControls(TestRunner& runner) {
    // R01: unsupported config version.
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBusConfig cfg;
            cfg.version = 99;
            RnicSubsystemBus bus(cfg);
        },
        "R01 unsupported config version");

    // R02: zero mesh dimension or zero flit_bytes.
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBusConfig cfg;
            cfg.mesh_cols = 0;
            RnicSubsystemBus bus(cfg);
        },
        "R02 zero mesh_cols");
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBusConfig cfg;
            cfg.flit_bytes = 0;
            RnicSubsystemBus bus(cfg);
        },
        "R02 zero flit_bytes");

    // R03: nonzero timing or bandwidth surcharge.
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBusConfig cfg;
            cfg.arbitration_surcharge_ps = 5;
            RnicSubsystemBus bus(cfg);
        },
        "R03 nonzero arbitration_surcharge_ps");
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBusConfig cfg;
            cfg.link_bandwidth_bps = 400000000000ULL;
            RnicSubsystemBus bus(cfg);
        },
        "R03 nonzero link_bandwidth_bps");

    // R04: duplicate endpoint, signal, or slot declaration.
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBus bus;
            bus.registerEndpoint(
                RnicSubsystemEndpoint{RnicSubsystemKind::QueueCore, "0", 0, 0});
            bus.registerEndpoint(
                RnicSubsystemEndpoint{RnicSubsystemKind::QueueCore, "0", 0, 0});
        },
        "R04 duplicate endpoint");
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBus bus;
            bus.registerEndpoint(
                RnicSubsystemEndpoint{RnicSubsystemKind::QueueCore, "0", 0, 0});
            bus.declareSignal(
                "queue_core:0",
                RnicSignalDecl{"sig", RnicBusMessageClass::QpcContext});
            bus.declareSignal(
                "queue_core:0",
                RnicSignalDecl{"sig", RnicBusMessageClass::QpcContext});
        },
        "R04 duplicate signal");
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBus bus;
            bus.registerEndpoint(
                RnicSubsystemEndpoint{RnicSubsystemKind::QueueCore, "0", 0, 0});
            bus.declareSlot(
                "queue_core:0",
                RnicSlotDecl{"slot", RnicBusMessageClass::QpcContext});
            bus.declareSlot(
                "queue_core:0",
                RnicSlotDecl{"slot", RnicBusMessageClass::QpcContext});
        },
        "R04 duplicate slot");

    // R05: out-of-bounds NoC tile coordinate.
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBus bus;
            bus.registerEndpoint(
                RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "x", 2, 0});
        },
        "R05 out-of-bounds tile");

    // R06: connect with undeclared endpoint, signal, or slot.
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBus bus;
            bus.registerEndpoint(
                RnicSubsystemEndpoint{RnicSubsystemKind::QueueCore, "0", 0, 0});
            bus.declareSignal(
                "queue_core:0",
                RnicSignalDecl{"sig", RnicBusMessageClass::QpcContext});
            bus.connect(
                "queue_core:0",
                "sig",
                "qpc_management:0",
                "on_sig",
                RnicBusVirtualChannel::Vc1Context);
        },
        "R06 undeclared target endpoint");

    // R07: mismatched signal and slot message class.
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBus bus;
            bus.registerEndpoint(
                RnicSubsystemEndpoint{RnicSubsystemKind::QueueCore, "0", 0, 0});
            bus.registerEndpoint(RnicSubsystemEndpoint{
                RnicSubsystemKind::QpcManagement, "0", 0, 1});
            bus.declareSignal(
                "queue_core:0",
                RnicSignalDecl{"sig", RnicBusMessageClass::QpcContext});
            bus.declareSlot(
                "qpc_management:0",
                RnicSlotDecl{"on_sig", RnicBusMessageClass::DmaTransaction});
            bus.connect(
                "queue_core:0",
                "sig",
                "qpc_management:0",
                "on_sig",
                RnicBusVirtualChannel::Vc1Context);
        },
        "R07 message class mismatch");

    // R08: duplicate signal-to-slot connection.
    runner.expectThrow<std::invalid_argument>(
        [] {
            RnicSubsystemBus bus;
            bus.registerEndpoint(
                RnicSubsystemEndpoint{RnicSubsystemKind::QueueCore, "0", 0, 0});
            bus.registerEndpoint(RnicSubsystemEndpoint{
                RnicSubsystemKind::QpcManagement, "0", 0, 1});
            bus.declareSignal(
                "queue_core:0",
                RnicSignalDecl{"sig", RnicBusMessageClass::QpcContext});
            bus.declareSlot(
                "qpc_management:0",
                RnicSlotDecl{"on_sig", RnicBusMessageClass::QpcContext});
            bus.connect(
                "queue_core:0",
                "sig",
                "qpc_management:0",
                "on_sig",
                RnicBusVirtualChannel::Vc1Context);
            bus.connect(
                "queue_core:0",
                "sig",
                "qpc_management:0",
                "on_sig",
                RnicBusVirtualChannel::Vc1Context);
        },
        "R08 duplicate connection");

    // R09: register or connect after seal().
    runner.expectThrow<std::logic_error>(
        [] {
            RnicSubsystemBus bus;
            bus.registerEndpoint(
                RnicSubsystemEndpoint{RnicSubsystemKind::QueueCore, "0", 0, 0});
            bus.seal();
            bus.registerEndpoint(RnicSubsystemEndpoint{
                RnicSubsystemKind::QpcManagement, "0", 0, 1});
        },
        "R09 register after seal");

    // R10: emit before seal or on disabled bus.
    runner.expectThrow<std::logic_error>(
        [] {
            RnicSubsystemBus bus;
            bus.registerEndpoint(
                RnicSubsystemEndpoint{RnicSubsystemKind::QueueCore, "0", 0, 0});
            bus.declareSignal(
                "queue_core:0",
                RnicSignalDecl{"sig", RnicBusMessageClass::QpcContext});
            bus.emitSignal(0, "queue_core:0", "sig", RnicBusPayload{});
        },
        "R10 emit before seal");
    runner.expectThrow<std::logic_error>(
        [] {
            RnicSubsystemBusConfig cfg;
            cfg.enabled = false;
            RnicSubsystemBus bus(cfg);
            bus.emitSignal(0, "queue_core:0", "sig", RnicBusPayload{});
        },
        "R10 emit on disabled bus");
}

void testExactOraclesAndNeutrality(TestRunner& runner) {
    // E1: scalar device, 1 WQE.
    {
        RnicDeviceConfig cfg;
        cfg.work_queue.doorbell_service_ps = 100;
        cfg.work_queue.wqe_fetch_service_ps = 200;
        cfg.work_queue.qpc_lookup_service_ps = 300;
        cfg.work_queue.cqe_write_service_ps = 400;
        RnicDevice dev(cfg);
        WorkRequest wr;
        wr.wr_id = 1;
        wr.payload_bytes = 4096;
        dev.postSend(wr, 1000);
        dev.ringDoorbell(1000);
        const Picoseconds done_ps = drainInertDevice(dev, 1000);

        const auto& bus = dev.subsystemBus();
        runner.check(bus.connections().size() == 4, "E1 connections == 4");
        runner.check(bus.counters().crossings == 4, "E1 crossings == 4");
        runner.check(bus.events().size() == 8, "E1 events == 8");
        runner.check(bus.counters().injected_bytes == 320, "E1 bytes == 320");
        runner.check(bus.counters().injected_flits == 11, "E1 flits == 11");
        runner.check(bus.counters().link_flits == 13, "E1 link_flits == 13");

        // G3: quiet and disabled modes preserve exact timeline and hash.
        RnicDeviceConfig quiet_cfg = cfg;
        quiet_cfg.bus.record_events = false;
        RnicDevice quiet_dev(quiet_cfg);
        quiet_dev.postSend(wr, 1000);
        quiet_dev.ringDoorbell(1000);
        const Picoseconds quiet_done_ps = drainInertDevice(quiet_dev, 1000);

        RnicDeviceConfig off_cfg = cfg;
        off_cfg.bus.enabled = false;
        RnicDevice off_dev(off_cfg);
        off_dev.postSend(wr, 1000);
        off_dev.ringDoorbell(1000);
        const Picoseconds off_done_ps = drainInertDevice(off_dev, 1000);

        runner.check(
            done_ps == quiet_done_ps && done_ps == off_done_ps,
            "G3 scalar completion timestamp neutrality");
        runner.check(
            effectiveHardwareConfigSha256(dev)
                    == effectiveHardwareConfigSha256(quiet_dev)
                && effectiveHardwareConfigSha256(dev)
                    == effectiveHardwareConfigSha256(off_dev),
            "G3 effectiveHardwareConfigSha256 invariance");
        runner.check(
            quiet_dev.busEvents().empty()
                && quiet_dev.subsystemBus().counters().link_flits == 13,
            "B6 quiet mode zero retained events with matching counters");
        runner.check(
            off_dev.busEvents().empty()
                && off_dev.subsystemBus().applicability()
                    == RnicBusApplicability::NotApplicable,
            "G3 disabled bus not_applicable and empty");
    }

    // E2: PCIe-DMA device, 2 WQEs in 1 doorbell batch.
    {
        RnicDeviceConfig cfg;
        cfg.dma.enabled = true;
        cfg.work_queue.qpc_lookup_service_ps = 250;
        RnicDevice dev(cfg);
        for (std::uint64_t i = 1; i <= 2; ++i) {
            WorkRequest wr;
            wr.wr_id = i;
            wr.payload_bytes = 4096;
            dev.postSend(wr, 0);
        }
        dev.ringDoorbell(0);
        drainInertDevice(dev, 0);

        const auto& bus = dev.subsystemBus();
        runner.check(bus.connections().size() == 11, "E2 connections == 11");
        runner.check(bus.counters().crossings == 17, "E2 crossings == 17");
        runner.check(bus.events().size() == 34, "E2 events == 34");
        runner.check(
            bus.counters().injected_bytes == 1164, "E2 bytes == 1164");
        runner.check(bus.counters().injected_flits == 39, "E2 flits == 39");
        runner.check(bus.counters().link_flits == 43, "E2 link_flits == 43");
    }

    // E3 + E6: Tracked host-memory + PCIe-DMA device across flit widths.
    {
        const std::pair<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>>
            expected[] = {
                {16ULL, {593ULL, 638ULL}},
                {32ULL, {300ULL, 324ULL}},
                {64ULL, {154ULL, 168ULL}},
            };
        std::optional<Picoseconds> ref_done_ps;
        for (const auto& item : expected) {
            RnicDeviceConfig cfg = makeTrackedHostMemConfig();
            cfg.bus.flit_bytes = item.first;
            RnicDevice dev(cfg);
            WorkRequest wr;
            wr.wr_id = 1;
            wr.payload_bytes = 4096;
            wr.data_memory = WorkRequestDataMemory{
                kWorkRequestDataMemoryVersion, 16, 89, 0, 0};
            dev.postSend(wr, 0);
            dev.ringDoorbell(0);
            const Picoseconds done_ps = drainInertDevice(dev, 0);
            if (!ref_done_ps.has_value()) {
                ref_done_ps = done_ps;
            } else {
                runner.check(
                    done_ps == *ref_done_ps,
                    "E6 flit width preserves 0 ps WQE completion");
            }
            const auto& bus = dev.subsystemBus();
            runner.check(
                bus.connections().size() == 19, "E3 connections == 19");
            runner.check(bus.counters().crossings == 17, "E3 crossings == 17");
            runner.check(
                bus.counters().injected_bytes == 9468, "E3 bytes == 9468");
            runner.check(
                bus.counters().injected_flits == item.second.first,
                "E6 injected_flits exact");
            runner.check(
                bus.counters().link_flits == item.second.second,
                "E6 link_flits exact");
        }
    }

    // E4: Packetized ABI-v2 + CC reaction + PFC + RX CNP notification.
    {
        WirePacketPort wire;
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
        cfg.network.packetization.reaction.increase_step_bps = 5000000000ULL;
        cfg.network.packetization.reaction.increase_interval_ps = 55000000ULL;
        cfg.network.packetization.pfc_enabled = true;
        cfg.network.receive.enabled = true;
        cfg.network.receive.ingress_bytes = 65536;
        cfg.network.receive.drain_bps = 50000000000ULL;
        cfg.network.receive.notification.enabled = true;
        cfg.network.receive.notification.threshold_bytes = 1024;
        cfg.network.receive.notification.cnp_min_interval_ps = 1000000ULL;

        RnicDeviceAttachments att;
        att.network_port = &wire;
        RnicDevice dev(cfg, std::move(att));

        WorkRequest wr;
        wr.wr_id = 1;
        wr.payload_bytes = 12288;
        dev.postSend(wr, 0);
        dev.ringDoorbell(0);
        dev.progress(0);

        RnicRxPacket rx_pkt;
        rx_pkt.qpn = 1;
        rx_pkt.source = 2;
        rx_pkt.psn = 0;
        rx_pkt.payload_bytes = 4096;
        rx_pkt.wire_bytes = 4160;
        const RnicRxResult rx_res = dev.onReceivedPacket(rx_pkt, 100);
        runner.check(rx_res.has_cnp, "E4 RX notification raised CNP");

        NetworkEvent cnp;
        cnp.abi_version = kNetworkPortAbiVersionV2;
        cnp.scope = NetworkEventScope::TransportControl;
        cnp.kind = NetworkEventKind::CnpReceived;
        cnp.event_time_ps = 200;
        dev.onNetworkEvent(cnp);

        NetworkEvent rate_ev;
        rate_ev.abi_version = kNetworkPortAbiVersionV2;
        rate_ev.scope = NetworkEventScope::TransportControl;
        rate_ev.kind = NetworkEventKind::RateUpdated;
        rate_ev.has_effective_rate = true;
        rate_ev.effective_rate_bps = 80000000000ULL;
        rate_ev.event_time_ps = 300;
        dev.onNetworkEvent(rate_ev);

        NetworkEvent pfc_pause;
        pfc_pause.abi_version = kNetworkPortAbiVersionV2;
        pfc_pause.scope = NetworkEventScope::TransportControl;
        pfc_pause.kind = NetworkEventKind::PfcPaused;
        pfc_pause.has_pause_duration = true;
        pfc_pause.pause_duration_ps = 500;
        pfc_pause.event_time_ps = 400;
        dev.onNetworkEvent(pfc_pause);

        NetworkEvent pfc_resume;
        pfc_resume.abi_version = kNetworkPortAbiVersionV2;
        pfc_resume.scope = NetworkEventScope::TransportControl;
        pfc_resume.kind = NetworkEventKind::PfcResumed;
        pfc_resume.event_time_ps = 600;
        dev.onNetworkEvent(pfc_resume);

        Picoseconds now_ps = 600;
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

        const auto& bus = dev.subsystemBus();
        runner.check(bus.counters().crossings == 12, "E4 crossings == 12");
        runner.check(bus.events().size() == 24, "E4 events == 24");
        runner.check(bus.counters().injected_flits == 19, "E4 flits == 19");
        runner.check(bus.counters().link_flits == 29, "E4 link_flits == 29");
    }

    // E5: 3x2 custom mesh 1-to-3 fan-out + 2-to-1 fan-in.
    {
        RnicSubsystemBusConfig cfg;
        cfg.mesh_cols = 3;
        cfg.mesh_rows = 2;
        cfg.flit_bytes = 32;
        RnicSubsystemBus bus(cfg);

        bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "bcast", 0, 0});
        bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "sub_a", 1, 0});
        bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "sub_b", 2, 0});
        bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "sub_c", 2, 1});
        bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "prod_0", 0, 1});
        bus.registerEndpoint(
            RnicSubsystemEndpoint{RnicSubsystemKind::Custom, "prod_1", 1, 1});

        std::vector<std::string> order;
        std::size_t fanin_hits = 0;

        bus.declareSignal(
            "custom:bcast",
            RnicSignalDecl{"epoch_sync", RnicBusMessageClass::DoorbellControl});
        bus.declareSlot(
            "custom:sub_a",
            RnicSlotDecl{"on_epoch", RnicBusMessageClass::DoorbellControl},
            [&](const RnicBusPayload&) { order.push_back("sub_a"); });
        bus.declareSlot(
            "custom:sub_b",
            RnicSlotDecl{"on_epoch", RnicBusMessageClass::DoorbellControl},
            [&](const RnicBusPayload&) { order.push_back("sub_b"); });
        bus.declareSlot(
            "custom:sub_c",
            RnicSlotDecl{"on_epoch", RnicBusMessageClass::DoorbellControl},
            [&](const RnicBusPayload&) { order.push_back("sub_c"); });

        bus.declareSignal(
            "custom:prod_0",
            RnicSignalDecl{"done", RnicBusMessageClass::CompletionEvent});
        bus.declareSignal(
            "custom:prod_1",
            RnicSignalDecl{"done", RnicBusMessageClass::CompletionEvent});
        bus.declareSlot(
            "custom:sub_c",
            RnicSlotDecl{"on_done", RnicBusMessageClass::CompletionEvent},
            [&](const RnicBusPayload&) { ++fanin_hits; });

        bus.connect(
            "custom:bcast",
            "epoch_sync",
            "custom:sub_a",
            "on_epoch",
            RnicBusVirtualChannel::Vc0Control);
        bus.connect(
            "custom:bcast",
            "epoch_sync",
            "custom:sub_b",
            "on_epoch",
            RnicBusVirtualChannel::Vc0Control);
        bus.connect(
            "custom:bcast",
            "epoch_sync",
            "custom:sub_c",
            "on_epoch",
            RnicBusVirtualChannel::Vc0Control);
        bus.connect(
            "custom:prod_0",
            "done",
            "custom:sub_c",
            "on_done",
            RnicBusVirtualChannel::Vc3Completion);
        bus.connect(
            "custom:prod_1",
            "done",
            "custom:sub_c",
            "on_done",
            RnicBusVirtualChannel::Vc3Completion);
        bus.seal();

        bus.emitSignal(
            100,
            "custom:bcast",
            "epoch_sync",
            RnicBusPayload{1, 0, 1, 0, 64ULL, "sync"});
        bus.emitSignal(
            200,
            "custom:prod_0",
            "done",
            RnicBusPayload{1, 1, 1, 0, 32ULL, "p0"});
        bus.emitSignal(
            300,
            "custom:prod_1",
            "done",
            RnicBusPayload{1, 2, 1, 0, 32ULL, "p1"});
        bus.validateInvariants();

        runner.check(
            order == std::vector<std::string>{"sub_a", "sub_b", "sub_c"},
            "E5 fan-out registration order");
        runner.check(fanin_hits == 2, "E5 fan-in invocations == 2");
        runner.check(bus.counters().emissions == 3, "E5 emissions == 3");
        runner.check(bus.counters().crossings == 5, "E5 crossings == 5");
        runner.check(bus.events().size() == 10, "E5 events == 10");
        runner.check(bus.counters().injected_bytes == 256, "E5 bytes == 256");
        runner.check(bus.counters().injected_flits == 8, "E5 flits == 8");
        runner.check(bus.counters().link_flits == 15, "E5 link_flits == 15");
        runner.check(
            !renderRnicBusEventsJson(bus).empty()
                && !renderRnicBusSummaryJson(bus).empty(),
            "JSON renderers produce non-empty output");
    }

    // B5: Shared multi-QP subsystem bus + shared PCIe fabric.
    {
        auto shared_fabric =
            std::make_shared<PcieFabric>(defaultPcieFabricConfig());
        auto shared_bus = std::make_shared<RnicSubsystemBus>();

        RnicDeviceConfig cfg1 = makeTrackedHostMemConfig(1, 901, 10, 1);
        cfg1.dma.shared_ordering_domain_namespace = 11;
        RnicDeviceAttachments att1;
        att1.shared_pcie_fabric = shared_fabric;
        att1.shared_subsystem_bus = shared_bus;
        RnicDevice qp1(cfg1, std::move(att1));

        RnicDeviceConfig cfg2 = makeTrackedHostMemConfig(2, 902, 110, 20);
        cfg2.dma.shared_ordering_domain_namespace = 12;
        RnicDeviceAttachments att2;
        att2.shared_pcie_fabric = shared_fabric;
        att2.shared_subsystem_bus = shared_bus;
        RnicDevice qp2(cfg2, std::move(att2));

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

        Picoseconds now_ps = 0;
        for (;;) {
            qp1.progress(now_ps);
            qp2.progress(now_ps);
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
            now_ps = *next;
        }
        qp1.pollCompletionQueue(16, now_ps);
        qp2.pollCompletionQueue(16, now_ps);
        qp1.validateInvariants();
        qp2.validateInvariants();
        shared_bus->validateInvariants();

        runner.check(
            shared_bus->counters().crossings == 34
                && shared_bus->events().size() == 68
                && shared_bus->counters().link_flits == 648,
            "B5 shared multi-QP sum conservation");
    }
}

}  // namespace

int main() {
    TestRunner runner;
    testRefusalControls(runner);
    testExactOraclesAndNeutrality(runner);
    return runner.failures() == 0 ? 0 : 1;
}
