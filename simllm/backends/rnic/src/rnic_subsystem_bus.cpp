#include "simllm/rnic/rnic_subsystem_bus.h"

#include <algorithm>
#include <cctype>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace simllm::rnic {
namespace {

Picoseconds checkedAdd(Picoseconds lhs, Picoseconds rhs, const char* what) {
    if (rhs > std::numeric_limits<Picoseconds>::max() - lhs) {
        throw std::overflow_error(std::string("RNIC subsystem bus ") + what);
    }
    return lhs + rhs;
}

std::uint64_t checkedMul(
    std::uint64_t lhs,
    std::uint64_t rhs,
    const char* what) {
    if (lhs != 0 && rhs > std::numeric_limits<std::uint64_t>::max() / lhs) {
        throw std::overflow_error(std::string("RNIC subsystem bus ") + what);
    }
    return lhs * rhs;
}

bool validIdentifier(const std::string& text) {
    if (text.empty()) {
        return false;
    }
    for (unsigned char ch : text) {
        if (std::isspace(ch) != 0 || ch == ':' || ch == '.' || ch == '-'
            || ch == '>') {
            if (ch == '-') {
                // Hyphens are fine when not part of '->', checked below.
                continue;
            }
            return false;
        }
    }
    return text.find("->") == std::string::npos;
}

bool validTag(const std::string& text) {
    for (unsigned char ch : text) {
        if (ch < 0x20U || ch == 0x7FU) {
            return false;
        }
    }
    return true;
}

bool validSubsystemKind(RnicSubsystemKind kind) noexcept {
    switch (kind) {
    case RnicSubsystemKind::QueueCore:
    case RnicSubsystemKind::PcieDma:
    case RnicSubsystemKind::QpcManagement:
    case RnicSubsystemKind::Cca:
    case RnicSubsystemKind::Custom:
        return true;
    default:
        return false;
    }
}

bool validVirtualChannel(RnicBusVirtualChannel vc) noexcept {
    switch (vc) {
    case RnicBusVirtualChannel::Vc0Control:
    case RnicBusVirtualChannel::Vc1Context:
    case RnicBusVirtualChannel::Vc2Dma:
    case RnicBusVirtualChannel::Vc3Completion:
        return true;
    default:
        return false;
    }
}

bool validMessageClass(RnicBusMessageClass message_class) noexcept {
    switch (message_class) {
    case RnicBusMessageClass::DoorbellControl:
    case RnicBusMessageClass::QpcContext:
    case RnicBusMessageClass::DmaTransaction:
    case RnicBusMessageClass::CcaPacketize:
    case RnicBusMessageClass::CcaFeedback:
    case RnicBusMessageClass::CompletionEvent:
        return true;
    default:
        return false;
    }
}

std::vector<RnicNocLinkId> computeXyRouteLinks(
    std::uint32_t sx,
    std::uint32_t sy,
    std::uint32_t dx,
    std::uint32_t dy) {
    std::vector<RnicNocLinkId> links;
    std::uint32_t cur_x = sx;
    while (cur_x != dx) {
        const std::uint32_t next_x = cur_x < dx ? cur_x + 1U : cur_x - 1U;
        links.push_back(RnicNocLinkId{cur_x, sy, next_x, sy});
        cur_x = next_x;
    }
    std::uint32_t cur_y = sy;
    while (cur_y != dy) {
        const std::uint32_t next_y = cur_y < dy ? cur_y + 1U : cur_y - 1U;
        links.push_back(RnicNocLinkId{dx, cur_y, dx, next_y});
        cur_y = next_y;
    }
    return links;
}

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
        case '\b':
            out << "\\b";
            break;
        case '\f':
            out << "\\f";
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

std::string renderLinkJson(const RnicNocLinkId& link) {
    std::ostringstream out;
    out << "{\"from_x\":" << link.from_x
        << ",\"from_y\":" << link.from_y
        << ",\"to_x\":" << link.to_x
        << ",\"to_y\":" << link.to_y << "}";
    return out.str();
}

std::string renderRouteLinksJson(const std::vector<RnicNocLinkId>& links) {
    std::ostringstream out;
    out << '[';
    for (std::size_t idx = 0; idx < links.size(); ++idx) {
        if (idx != 0) {
            out << ',';
        }
        out << renderLinkJson(links[idx]);
    }
    out << ']';
    return out.str();
}

std::string renderPayloadJson(const RnicBusPayload& payload) {
    std::ostringstream out;
    out << "{\"batch_id\":" << payload.batch_id
        << ",\"qpn\":" << payload.qpn
        << ",\"tag\":" << jsonEscape(payload.tag)
        << ",\"token\":" << payload.token
        << ",\"transfer_bytes\":" << payload.transfer_bytes
        << ",\"wqe_id\":" << payload.wqe_id << "}";
    return out.str();
}

}  // namespace

const char* toString(RnicSubsystemKind kind) noexcept {
    switch (kind) {
    case RnicSubsystemKind::QueueCore:
        return "queue_core";
    case RnicSubsystemKind::PcieDma:
        return "pcie_dma";
    case RnicSubsystemKind::QpcManagement:
        return "qpc_management";
    case RnicSubsystemKind::Cca:
        return "cca";
    case RnicSubsystemKind::Custom:
        return "custom";
    default:
        return "invalid";
    }
}

const char* toString(RnicBusApplicability applicability) noexcept {
    switch (applicability) {
    case RnicBusApplicability::Applicable:
        return "applicable";
    case RnicBusApplicability::NotApplicable:
        return "not_applicable";
    default:
        return "invalid";
    }
}

const char* toString(RnicBusVirtualChannel vc) noexcept {
    switch (vc) {
    case RnicBusVirtualChannel::Vc0Control:
        return "vc0_control";
    case RnicBusVirtualChannel::Vc1Context:
        return "vc1_context";
    case RnicBusVirtualChannel::Vc2Dma:
        return "vc2_dma";
    case RnicBusVirtualChannel::Vc3Completion:
        return "vc3_completion";
    default:
        return "invalid";
    }
}

const char* toString(RnicBusMessageClass message_class) noexcept {
    switch (message_class) {
    case RnicBusMessageClass::DoorbellControl:
        return "doorbell_control";
    case RnicBusMessageClass::QpcContext:
        return "qpc_context";
    case RnicBusMessageClass::DmaTransaction:
        return "dma_transaction";
    case RnicBusMessageClass::CcaPacketize:
        return "cca_packetize";
    case RnicBusMessageClass::CcaFeedback:
        return "cca_feedback";
    case RnicBusMessageClass::CompletionEvent:
        return "completion_event";
    default:
        return "invalid";
    }
}

const char* toString(RnicBusEventPhase phase) noexcept {
    switch (phase) {
    case RnicBusEventPhase::SignalEmitted:
        return "signal_emitted";
    case RnicBusEventPhase::SlotInvoked:
        return "slot_invoked";
    default:
        return "invalid";
    }
}

void validateRnicSubsystemBusConfig(const RnicSubsystemBusConfig& config) {
    if (config.version != kRnicSubsystemBusConfigVersion) {
        throw std::invalid_argument(
            "unsupported RNIC subsystem bus config version");
    }
    if (config.mesh_cols == 0 || config.mesh_rows == 0) {
        throw std::invalid_argument(
            "RNIC subsystem bus NoC mesh dimensions must be positive");
    }
    if (config.flit_bytes == 0) {
        throw std::invalid_argument(
            "RNIC subsystem bus flit_bytes must be positive");
    }
    if (config.arbitration_surcharge_ps != 0 || config.hop_latency_ps != 0
        || config.link_bandwidth_bps != 0) {
        throw std::invalid_argument(
            "BACK-53 RNIC subsystem bus is contention-free and rejects "
            "nonzero arbitration, hop-latency, or bandwidth parameters");
    }
}

std::uint64_t computeRnicBusFlitCount(
    std::uint64_t transfer_bytes,
    std::uint64_t flit_bytes) {
    if (flit_bytes == 0) {
        throw std::invalid_argument(
            "RNIC subsystem bus flit_bytes must be positive");
    }
    if (transfer_bytes == 0) {
        return 1ULL;
    }
    return ((transfer_bytes - 1ULL) / flit_bytes) + 1ULL;
}

RnicNocTileCoord canonicalRnicSubsystemTile(RnicSubsystemKind kind) {
    switch (kind) {
    case RnicSubsystemKind::QueueCore:
        return RnicNocTileCoord{0U, 0U};
    case RnicSubsystemKind::PcieDma:
        return RnicNocTileCoord{1U, 0U};
    case RnicSubsystemKind::QpcManagement:
        return RnicNocTileCoord{0U, 1U};
    case RnicSubsystemKind::Cca:
        return RnicNocTileCoord{1U, 1U};
    case RnicSubsystemKind::Custom:
        return RnicNocTileCoord{0U, 0U};
    default:
        throw std::invalid_argument("invalid RNIC subsystem kind");
    }
}

bool RnicNocLinkId::operator<(const RnicNocLinkId& other) const noexcept {
    return std::tie(from_x, from_y, to_x, to_y)
        < std::tie(other.from_x, other.from_y, other.to_x, other.to_y);
}

bool RnicNocLinkId::operator==(const RnicNocLinkId& other) const noexcept {
    return from_x == other.from_x && from_y == other.from_y
        && to_x == other.to_x && to_y == other.to_y;
}

std::string RnicSubsystemEndpoint::endpointId() const {
    return std::string(toString(kind)) + ":" + instance_id;
}

class RnicSubsystemBus::Impl {
public:
    struct RegisteredSlot {
        RnicSlotDecl decl;
        RnicSlotCallback callback;
    };

    struct RegisteredEndpoint {
        RnicSubsystemEndpoint endpoint;
        std::map<std::string, RnicSignalDecl> signals;
        std::map<std::string, RegisteredSlot> slots;
        std::map<std::string, std::vector<std::size_t>> outgoing_connections;
    };

    struct ScheduledEmission {
        std::string source_endpoint_id;
        std::string signal_name;
        RnicBusPayload payload;
    };

    explicit Impl(RnicSubsystemBusConfig config)
        : config_(std::move(config)) {
        validateRnicSubsystemBusConfig(config_);
        for (const RnicBusVirtualChannel vc : {
                 RnicBusVirtualChannel::Vc0Control,
                 RnicBusVirtualChannel::Vc1Context,
                 RnicBusVirtualChannel::Vc2Dma,
                 RnicBusVirtualChannel::Vc3Completion}) {
            RnicBusVcSummary summary;
            summary.vc = vc;
            vc_summaries_.emplace(vc, summary);
        }
    }

    void requireEnabledForMutation(const char* action) const {
        if (!config_.enabled) {
            throw std::logic_error(
                std::string("disabled RNIC subsystem bus rejects ") + action);
        }
    }

    void requireOpenForComposition(const char* action) const {
        requireEnabledForMutation(action);
        if (sealed_) {
            throw std::logic_error(
                std::string("sealed RNIC subsystem bus rejects ") + action);
        }
    }

    void requireSealedForTraffic(const char* action) const {
        requireEnabledForMutation(action);
        if (!sealed_) {
            throw std::logic_error(
                std::string("unsealed RNIC subsystem bus rejects ") + action);
        }
    }

    void registerEndpoint(const RnicSubsystemEndpoint& endpoint) {
        requireOpenForComposition("registerEndpoint");
        if (!validSubsystemKind(endpoint.kind)) {
            throw std::invalid_argument("invalid RNIC subsystem kind");
        }
        if (!validIdentifier(endpoint.instance_id)) {
            throw std::invalid_argument(
                "RNIC subsystem endpoint instance_id is invalid");
        }
        if (endpoint.tile_x >= config_.mesh_cols
            || endpoint.tile_y >= config_.mesh_rows) {
            throw std::invalid_argument(
                "RNIC subsystem endpoint tile coordinate exceeds NoC mesh");
        }
        const std::string id = endpoint.endpointId();
        RegisteredEndpoint entry;
        entry.endpoint = endpoint;
        if (!endpoints_.emplace(id, std::move(entry)).second) {
            throw std::invalid_argument(
                "duplicate RNIC subsystem endpoint registration");
        }
        endpoint_order_.push_back(id);
    }

    void declareSignal(
        const std::string& endpoint_id,
        const RnicSignalDecl& signal) {
        requireOpenForComposition("declareSignal");
        const auto ep_it = endpoints_.find(endpoint_id);
        if (ep_it == endpoints_.end()) {
            throw std::invalid_argument(
                "cannot declare signal on unregistered RNIC endpoint");
        }
        if (!validIdentifier(signal.name)) {
            throw std::invalid_argument("invalid RNIC signal name");
        }
        if (!validMessageClass(signal.message_class)) {
            throw std::invalid_argument("invalid RNIC signal message class");
        }
        if (!ep_it->second.signals.emplace(signal.name, signal).second) {
            throw std::invalid_argument(
                "duplicate RNIC signal declaration on endpoint");
        }
    }

    void declareSlot(
        const std::string& endpoint_id,
        const RnicSlotDecl& slot,
        RnicSlotCallback callback) {
        requireOpenForComposition("declareSlot");
        const auto ep_it = endpoints_.find(endpoint_id);
        if (ep_it == endpoints_.end()) {
            throw std::invalid_argument(
                "cannot declare slot on unregistered RNIC endpoint");
        }
        if (!validIdentifier(slot.name)) {
            throw std::invalid_argument("invalid RNIC slot name");
        }
        if (!validMessageClass(slot.message_class)) {
            throw std::invalid_argument("invalid RNIC slot message class");
        }
        RegisteredSlot registered{slot, std::move(callback)};
        if (!ep_it->second.slots.emplace(slot.name, std::move(registered))
                 .second) {
            throw std::invalid_argument(
                "duplicate RNIC slot declaration on endpoint");
        }
    }

    std::uint64_t connect(
        const std::string& source_endpoint_id,
        const std::string& signal_name,
        const std::string& target_endpoint_id,
        const std::string& slot_name,
        RnicBusVirtualChannel vc) {
        requireOpenForComposition("connect");
        if (!validVirtualChannel(vc)) {
            throw std::invalid_argument("invalid RNIC bus virtual channel");
        }
        const auto src_it = endpoints_.find(source_endpoint_id);
        const auto dst_it = endpoints_.find(target_endpoint_id);
        if (src_it == endpoints_.end() || dst_it == endpoints_.end()) {
            throw std::invalid_argument(
                "RNIC signal-slot connect references an unregistered endpoint");
        }
        if (source_endpoint_id == target_endpoint_id) {
            throw std::invalid_argument(
                "RNIC signal-slot bus rejects self-loop endpoint connections");
        }
        const auto sig_it = src_it->second.signals.find(signal_name);
        if (sig_it == src_it->second.signals.end()) {
            throw std::invalid_argument(
                "RNIC signal-slot connect references an undeclared signal");
        }
        const auto slot_it = dst_it->second.slots.find(slot_name);
        if (slot_it == dst_it->second.slots.end()) {
            throw std::invalid_argument(
                "RNIC signal-slot connect references an undeclared slot");
        }
        if (sig_it->second.message_class != slot_it->second.decl.message_class) {
            throw std::invalid_argument(
                "RNIC signal and slot message classes do not match");
        }
        const auto edge_key = std::make_tuple(
            source_endpoint_id, signal_name, target_endpoint_id, slot_name);
        if (!connection_keys_.insert(edge_key).second) {
            throw std::invalid_argument(
                "duplicate RNIC signal-to-slot connection");
        }

        std::vector<RnicNocLinkId> route_links = computeXyRouteLinks(
            src_it->second.endpoint.tile_x,
            src_it->second.endpoint.tile_y,
            dst_it->second.endpoint.tile_x,
            dst_it->second.endpoint.tile_y);

        const std::uint64_t connection_id = next_connection_id_++;
        RnicSignalSlotConnection conn;
        conn.connection_id = connection_id;
        conn.source_endpoint_id = source_endpoint_id;
        conn.signal_name = signal_name;
        conn.target_endpoint_id = target_endpoint_id;
        conn.slot_name = slot_name;
        conn.message_class = sig_it->second.message_class;
        conn.vc = vc;
        conn.hop_count = static_cast<std::uint32_t>(route_links.size());
        conn.route_links = std::move(route_links);

        const std::size_t conn_index = connections_.size();
        connections_.push_back(std::move(conn));
        src_it->second.outgoing_connections[signal_name].push_back(conn_index);
        return connection_id;
    }

    void seal() {
        requireOpenForComposition("seal");
        sealed_ = true;
    }

    void validateEmissionTarget(
        const std::string& source_endpoint_id,
        const std::string& signal_name,
        const RnicBusPayload& payload) const {
        const auto src_it = endpoints_.find(source_endpoint_id);
        if (src_it == endpoints_.end()) {
            throw std::invalid_argument(
                "RNIC signal emission references an unregistered endpoint");
        }
        if (src_it->second.signals.find(signal_name)
            == src_it->second.signals.end()) {
            throw std::invalid_argument(
                "RNIC signal emission references an undeclared signal");
        }
        if (!validTag(payload.tag)) {
            throw std::invalid_argument(
                "RNIC bus payload tag contains control characters");
        }
    }

    void scheduleSignal(
        Picoseconds crossing_at_ps,
        const std::string& source_endpoint_id,
        const std::string& signal_name,
        const RnicBusPayload& payload) {
        requireSealedForTraffic("scheduleSignal");
        if (crossing_at_ps < last_flushed_time_ps_) {
            throw std::logic_error(
                "RNIC subsystem bus scheduled signal predates flushed horizon");
        }
        validateEmissionTarget(source_endpoint_id, signal_name, payload);
        const std::uint64_t seq = next_schedule_sequence_++;
        pending_.emplace(
            std::make_pair(crossing_at_ps, seq),
            ScheduledEmission{source_endpoint_id, signal_name, payload});
    }

    std::size_t deliverNow(
        Picoseconds crossing_at_ps,
        const std::string& source_endpoint_id,
        const std::string& signal_name,
        const RnicBusPayload& payload) {
        if (crossing_at_ps < last_delivered_time_ps_) {
            throw std::logic_error(
                "RNIC subsystem bus delivery timestamp regressed");
        }
        const auto src_it = endpoints_.find(source_endpoint_id);
        if (src_it == endpoints_.end()) {
            throw std::logic_error(
                "RNIC subsystem bus lost source endpoint at delivery");
        }
        const auto out_it =
            src_it->second.outgoing_connections.find(signal_name);
        if (out_it == src_it->second.outgoing_connections.end()
            || out_it->second.empty()) {
            last_delivered_time_ps_ = crossing_at_ps;
            return 0U;
        }

        const std::vector<std::size_t>& conn_indices = out_it->second;
        const std::size_t fanout_count = conn_indices.size();
        const std::uint64_t emission_id = next_emission_id_++;
        const std::uint64_t flit_count =
            computeRnicBusFlitCount(payload.transfer_bytes, config_.flit_bytes);

        ++counters_.emissions;
        last_delivered_time_ps_ = crossing_at_ps;

        for (std::size_t fanout_idx = 0; fanout_idx < fanout_count;
             ++fanout_idx) {
            const RnicSignalSlotConnection& conn =
                connections_[conn_indices[fanout_idx]];
            const std::uint64_t crossing_id = next_crossing_id_++;
            const std::uint64_t crossing_link_flits =
                checkedMul(flit_count, conn.hop_count, "link-flit overflow");

            ++counters_.crossings;
            counters_.events_emitted = checkedAdd(
                counters_.events_emitted, 2ULL, "event counter overflow");
            counters_.injected_bytes = checkedAdd(
                counters_.injected_bytes,
                payload.transfer_bytes,
                "injected-byte overflow");
            counters_.injected_flits = checkedAdd(
                counters_.injected_flits,
                flit_count,
                "injected-flit overflow");
            counters_.link_flits = checkedAdd(
                counters_.link_flits,
                crossing_link_flits,
                "link-flit total overflow");

            RnicBusVcSummary& vc_summary = vc_summaries_.at(conn.vc);
            ++vc_summary.crossings;
            vc_summary.injected_bytes = checkedAdd(
                vc_summary.injected_bytes,
                payload.transfer_bytes,
                "VC byte overflow");
            vc_summary.injected_flits = checkedAdd(
                vc_summary.injected_flits,
                flit_count,
                "VC flit overflow");
            vc_summary.link_flits = checkedAdd(
                vc_summary.link_flits,
                crossing_link_flits,
                "VC link-flit overflow");

            for (const RnicNocLinkId& link : conn.route_links) {
                RnicBusLinkSummary& link_summary = link_summaries_[link];
                link_summary.link = link;
                ++link_summary.traversals;
                link_summary.bytes = checkedAdd(
                    link_summary.bytes,
                    payload.transfer_bytes,
                    "link byte overflow");
                link_summary.flits = checkedAdd(
                    link_summary.flits,
                    flit_count,
                    "link flit overflow");
            }

            if (config_.record_events) {
                RnicBusEvent emitted;
                emitted.sequence = next_event_sequence_++;
                emitted.emission_id = emission_id;
                emitted.crossing_id = crossing_id;
                emitted.fanout_index = fanout_idx;
                emitted.fanout_count = fanout_count;
                emitted.phase = RnicBusEventPhase::SignalEmitted;
                emitted.vc = conn.vc;
                emitted.message_class = conn.message_class;
                emitted.source_endpoint_id = conn.source_endpoint_id;
                emitted.signal_name = conn.signal_name;
                emitted.target_endpoint_id = conn.target_endpoint_id;
                emitted.slot_name = conn.slot_name;
                emitted.hop_count = conn.hop_count;
                emitted.route_links = conn.route_links;
                emitted.transfer_bytes = payload.transfer_bytes;
                emitted.flit_count = flit_count;
                emitted.emitted_at_ps = crossing_at_ps;
                emitted.delivered_at_ps = crossing_at_ps;
                emitted.arbitration_wait_ps = 0;
                emitted.service_delay_ps = 0;
                emitted.payload = payload;
                events_.push_back(std::move(emitted));
            }

            const auto dst_it = endpoints_.find(conn.target_endpoint_id);
            if (dst_it == endpoints_.end()) {
                throw std::logic_error(
                    "RNIC subsystem bus lost target endpoint at delivery");
            }
            const auto slot_it = dst_it->second.slots.find(conn.slot_name);
            if (slot_it == dst_it->second.slots.end()) {
                throw std::logic_error(
                    "RNIC subsystem bus lost target slot at delivery");
            }
            if (slot_it->second.callback) {
                slot_it->second.callback(payload);
            }

            if (config_.record_events) {
                RnicBusEvent invoked;
                invoked.sequence = next_event_sequence_++;
                invoked.emission_id = emission_id;
                invoked.crossing_id = crossing_id;
                invoked.fanout_index = fanout_idx;
                invoked.fanout_count = fanout_count;
                invoked.phase = RnicBusEventPhase::SlotInvoked;
                invoked.vc = conn.vc;
                invoked.message_class = conn.message_class;
                invoked.source_endpoint_id = conn.source_endpoint_id;
                invoked.signal_name = conn.signal_name;
                invoked.target_endpoint_id = conn.target_endpoint_id;
                invoked.slot_name = conn.slot_name;
                invoked.hop_count = conn.hop_count;
                invoked.route_links = conn.route_links;
                invoked.transfer_bytes = payload.transfer_bytes;
                invoked.flit_count = flit_count;
                invoked.emitted_at_ps = crossing_at_ps;
                invoked.delivered_at_ps = crossing_at_ps;
                invoked.arbitration_wait_ps = 0;
                invoked.service_delay_ps = 0;
                invoked.payload = payload;
                events_.push_back(std::move(invoked));
            }
        }
        return fanout_count;
    }

    std::size_t flushThrough(Picoseconds now_ps) {
        if (!config_.enabled) {
            return 0U;
        }
        if (now_ps < last_flushed_time_ps_) {
            throw std::logic_error(
                "RNIC subsystem bus flush time regressed");
        }
        if (!pending_.empty() && !sealed_) {
            throw std::logic_error(
                "unsealed RNIC subsystem bus holds scheduled traffic");
        }
        std::size_t delivered = 0U;
        while (!pending_.empty() && pending_.begin()->first.first <= now_ps) {
            const Picoseconds crossing_at_ps = pending_.begin()->first.first;
            ScheduledEmission item = std::move(pending_.begin()->second);
            pending_.erase(pending_.begin());
            delivered += deliverNow(
                crossing_at_ps,
                item.source_endpoint_id,
                item.signal_name,
                item.payload);
        }
        last_flushed_time_ps_ = now_ps;
        if (last_delivered_time_ps_ < now_ps) {
            last_delivered_time_ps_ = now_ps;
        }
        return delivered;
    }

    std::size_t emitSignal(
        Picoseconds now_ps,
        const std::string& source_endpoint_id,
        const std::string& signal_name,
        const RnicBusPayload& payload) {
        requireSealedForTraffic("emitSignal");
        validateEmissionTarget(source_endpoint_id, signal_name, payload);
        std::size_t delivered = flushThrough(now_ps);
        delivered += deliverNow(
            now_ps, source_endpoint_id, signal_name, payload);
        return delivered;
    }

    std::vector<RnicSubsystemEndpoint> endpoints() const {
        std::vector<RnicSubsystemEndpoint> result;
        result.reserve(endpoint_order_.size());
        for (const std::string& id : endpoint_order_) {
            result.push_back(endpoints_.at(id).endpoint);
        }
        return result;
    }

    std::vector<RnicBusVcSummary> vcSummaries() const {
        std::vector<RnicBusVcSummary> result;
        result.reserve(vc_summaries_.size());
        for (const auto& kv : vc_summaries_) {
            result.push_back(kv.second);
        }
        return result;
    }

    std::vector<RnicBusLinkSummary> linkSummaries() const {
        std::vector<RnicBusLinkSummary> result;
        result.reserve(link_summaries_.size());
        for (const auto& kv : link_summaries_) {
            result.push_back(kv.second);
        }
        return result;
    }

    void validateInvariants() const {
        validateRnicSubsystemBusConfig(config_);
        if (!config_.enabled) {
            if (sealed_ || !endpoints_.empty() || !connections_.empty()
                || !pending_.empty() || !events_.empty()
                || counters_.crossings != 0 || counters_.events_emitted != 0) {
                throw std::logic_error(
                    "disabled RNIC subsystem bus retained live state");
            }
            return;
        }
        if (counters_.events_emitted != counters_.crossings * 2ULL) {
            throw std::logic_error(
                "RNIC subsystem bus event counter disagrees with crossings");
        }
        if (config_.record_events) {
            if (events_.size() != counters_.events_emitted) {
                throw std::logic_error(
                    "RNIC subsystem bus retained event vector disagrees with "
                    "counters");
            }
        } else if (!events_.empty()) {
            throw std::logic_error(
                "quiet RNIC subsystem bus retained event records");
        }

        std::uint64_t vc_crossings = 0;
        std::uint64_t vc_bytes = 0;
        std::uint64_t vc_flits = 0;
        std::uint64_t vc_link_flits = 0;
        for (const auto& kv : vc_summaries_) {
            vc_crossings += kv.second.crossings;
            vc_bytes += kv.second.injected_bytes;
            vc_flits += kv.second.injected_flits;
            vc_link_flits += kv.second.link_flits;
        }
        if (vc_crossings != counters_.crossings
            || vc_bytes != counters_.injected_bytes
            || vc_flits != counters_.injected_flits
            || vc_link_flits != counters_.link_flits) {
            throw std::logic_error(
                "RNIC subsystem bus VC ledger disagrees with totals");
        }

        std::uint64_t sum_link_flits = 0;
        for (const auto& kv : link_summaries_) {
            sum_link_flits += kv.second.flits;
        }
        if (sum_link_flits != counters_.link_flits) {
            throw std::logic_error(
                "RNIC subsystem bus XY link-flit ledger disagrees with totals");
        }

        Picoseconds prev_time_ps = 0;
        for (std::size_t idx = 0; idx < events_.size(); idx += 2U) {
            if (idx + 1U >= events_.size()) {
                throw std::logic_error(
                    "RNIC subsystem bus has an unpaired event record");
            }
            const RnicBusEvent& emit_ev = events_[idx];
            const RnicBusEvent& slot_ev = events_[idx + 1U];
            if (emit_ev.sequence != idx + 1U
                || slot_ev.sequence != idx + 2U
                || emit_ev.phase != RnicBusEventPhase::SignalEmitted
                || slot_ev.phase != RnicBusEventPhase::SlotInvoked
                || emit_ev.emission_id != slot_ev.emission_id
                || emit_ev.crossing_id != slot_ev.crossing_id
                || emit_ev.source_endpoint_id != slot_ev.source_endpoint_id
                || emit_ev.signal_name != slot_ev.signal_name
                || emit_ev.target_endpoint_id != slot_ev.target_endpoint_id
                || emit_ev.slot_name != slot_ev.slot_name
                || emit_ev.emitted_at_ps < prev_time_ps
                || emit_ev.delivered_at_ps != emit_ev.emitted_at_ps
                || slot_ev.emitted_at_ps != emit_ev.emitted_at_ps
                || slot_ev.delivered_at_ps != emit_ev.emitted_at_ps
                || emit_ev.arbitration_wait_ps != 0
                || emit_ev.service_delay_ps != 0
                || slot_ev.arbitration_wait_ps != 0
                || slot_ev.service_delay_ps != 0
                || emit_ev.hop_count != emit_ev.route_links.size()) {
                throw std::logic_error(
                    "RNIC subsystem bus signal-slot event bijection or "
                    "zero-cost timestamp invariant failed");
            }
            prev_time_ps = emit_ev.emitted_at_ps;
        }
    }

    RnicSubsystemBusConfig config_;
    bool sealed_{false};
    Picoseconds last_flushed_time_ps_{0};
    Picoseconds last_delivered_time_ps_{0};

    std::map<std::string, RegisteredEndpoint> endpoints_;
    std::vector<std::string> endpoint_order_;
    std::vector<RnicSignalSlotConnection> connections_;
    std::set<std::tuple<std::string, std::string, std::string, std::string>>
        connection_keys_;
    std::map<std::pair<Picoseconds, std::uint64_t>, ScheduledEmission> pending_;

    std::vector<RnicBusEvent> events_;
    RnicSubsystemBusCounters counters_;
    std::map<RnicBusVirtualChannel, RnicBusVcSummary> vc_summaries_;
    std::map<RnicNocLinkId, RnicBusLinkSummary> link_summaries_;

    std::uint64_t next_connection_id_{1};
    std::uint64_t next_schedule_sequence_{1};
    std::uint64_t next_emission_id_{1};
    std::uint64_t next_crossing_id_{1};
    std::uint64_t next_event_sequence_{1};
};

RnicSubsystemBus::RnicSubsystemBus(RnicSubsystemBusConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

RnicSubsystemBus::~RnicSubsystemBus() = default;

void RnicSubsystemBus::registerEndpoint(const RnicSubsystemEndpoint& endpoint) {
    impl_->registerEndpoint(endpoint);
}

void RnicSubsystemBus::declareSignal(
    const std::string& endpoint_id,
    const RnicSignalDecl& signal) {
    impl_->declareSignal(endpoint_id, signal);
}

void RnicSubsystemBus::declareSlot(
    const std::string& endpoint_id,
    const RnicSlotDecl& slot,
    RnicSlotCallback callback) {
    impl_->declareSlot(endpoint_id, slot, std::move(callback));
}

std::uint64_t RnicSubsystemBus::connect(
    const std::string& source_endpoint_id,
    const std::string& signal_name,
    const std::string& target_endpoint_id,
    const std::string& slot_name,
    RnicBusVirtualChannel vc) {
    return impl_->connect(
        source_endpoint_id, signal_name, target_endpoint_id, slot_name, vc);
}

void RnicSubsystemBus::seal() {
    impl_->seal();
}

void RnicSubsystemBus::scheduleSignal(
    Picoseconds crossing_at_ps,
    const std::string& source_endpoint_id,
    const std::string& signal_name,
    const RnicBusPayload& payload) {
    impl_->scheduleSignal(
        crossing_at_ps, source_endpoint_id, signal_name, payload);
}

std::size_t RnicSubsystemBus::emitSignal(
    Picoseconds now_ps,
    const std::string& source_endpoint_id,
    const std::string& signal_name,
    const RnicBusPayload& payload) {
    return impl_->emitSignal(now_ps, source_endpoint_id, signal_name, payload);
}

std::size_t RnicSubsystemBus::flushThrough(Picoseconds now_ps) {
    return impl_->flushThrough(now_ps);
}

const RnicSubsystemBusConfig& RnicSubsystemBus::config() const noexcept {
    return impl_->config_;
}

RnicBusApplicability RnicSubsystemBus::applicability() const noexcept {
    return impl_->config_.enabled
        ? RnicBusApplicability::Applicable
        : RnicBusApplicability::NotApplicable;
}

bool RnicSubsystemBus::isSealed() const noexcept {
    return impl_->sealed_;
}

std::size_t RnicSubsystemBus::pendingScheduledCount() const noexcept {
    return impl_->pending_.size();
}

Picoseconds RnicSubsystemBus::lastFlushedTimePs() const noexcept {
    return impl_->last_flushed_time_ps_;
}

std::vector<RnicSubsystemEndpoint> RnicSubsystemBus::endpoints() const {
    return impl_->endpoints();
}

const std::vector<RnicSignalSlotConnection>&
RnicSubsystemBus::connections() const noexcept {
    return impl_->connections_;
}

const std::vector<RnicBusEvent>& RnicSubsystemBus::events() const noexcept {
    return impl_->events_;
}

const RnicSubsystemBusCounters& RnicSubsystemBus::counters() const noexcept {
    return impl_->counters_;
}

std::vector<RnicBusVcSummary> RnicSubsystemBus::vcSummaries() const {
    return impl_->vcSummaries();
}

std::vector<RnicBusLinkSummary> RnicSubsystemBus::linkSummaries() const {
    return impl_->linkSummaries();
}

void RnicSubsystemBus::validateInvariants() const {
    impl_->validateInvariants();
}

std::string renderRnicBusEventsJson(const RnicSubsystemBus& bus) {
    std::ostringstream out;
    out << '[';
    const std::vector<RnicBusEvent>& events = bus.events();
    for (std::size_t idx = 0; idx < events.size(); ++idx) {
        if (idx != 0) {
            out << ',';
        }
        const RnicBusEvent& ev = events[idx];
        out << "{\"arbitration_wait_ps\":" << ev.arbitration_wait_ps
            << ",\"crossing_id\":" << ev.crossing_id
            << ",\"delivered_at_ps\":" << ev.delivered_at_ps
            << ",\"emission_id\":" << ev.emission_id
            << ",\"emitted_at_ps\":" << ev.emitted_at_ps
            << ",\"fanout_count\":" << ev.fanout_count
            << ",\"fanout_index\":" << ev.fanout_index
            << ",\"flit_count\":" << ev.flit_count
            << ",\"hop_count\":" << ev.hop_count
            << ",\"message_class\":" << jsonEscape(toString(ev.message_class))
            << ",\"payload\":" << renderPayloadJson(ev.payload)
            << ",\"phase\":" << jsonEscape(toString(ev.phase))
            << ",\"route_links\":" << renderRouteLinksJson(ev.route_links)
            << ",\"schema\":" << jsonEscape(kRnicBusEventSchema)
            << ",\"sequence\":" << ev.sequence
            << ",\"service_delay_ps\":" << ev.service_delay_ps
            << ",\"signal_name\":" << jsonEscape(ev.signal_name)
            << ",\"slot_name\":" << jsonEscape(ev.slot_name)
            << ",\"source_endpoint_id\":" << jsonEscape(ev.source_endpoint_id)
            << ",\"target_endpoint_id\":" << jsonEscape(ev.target_endpoint_id)
            << ",\"transfer_bytes\":" << ev.transfer_bytes
            << ",\"vc\":" << jsonEscape(toString(ev.vc)) << "}";
    }
    out << ']';
    return out.str();
}

std::string renderRnicBusSummaryJson(const RnicSubsystemBus& bus) {
    const RnicSubsystemBusConfig& cfg = bus.config();
    const RnicSubsystemBusCounters& ctr = bus.counters();
    std::ostringstream out;
    out << "{\"applicability\":" << jsonEscape(toString(bus.applicability()))
        << ",\"config\":{\"enabled\":" << (cfg.enabled ? "true" : "false")
        << ",\"flit_bytes\":" << cfg.flit_bytes
        << ",\"mesh_cols\":" << cfg.mesh_cols
        << ",\"mesh_rows\":" << cfg.mesh_rows
        << ",\"record_events\":" << (cfg.record_events ? "true" : "false")
        << ",\"version\":" << cfg.version << "}"
        << ",\"connections\":" << bus.connections().size()
        << ",\"counters\":{\"crossings\":" << ctr.crossings
        << ",\"emissions\":" << ctr.emissions
        << ",\"events_emitted\":" << ctr.events_emitted
        << ",\"injected_bytes\":" << ctr.injected_bytes
        << ",\"injected_flits\":" << ctr.injected_flits
        << ",\"link_flits\":" << ctr.link_flits << "}"
        << ",\"endpoints\":" << bus.endpoints().size()
        << ",\"implementation\":"
        << jsonEscape(kRnicSubsystemBusImplementation)
        << ",\"links\":[";
    const std::vector<RnicBusLinkSummary> links = bus.linkSummaries();
    for (std::size_t idx = 0; idx < links.size(); ++idx) {
        if (idx != 0) {
            out << ',';
        }
        out << "{\"bytes\":" << links[idx].bytes
            << ",\"flits\":" << links[idx].flits
            << ",\"link\":" << renderLinkJson(links[idx].link)
            << ",\"traversals\":" << links[idx].traversals << "}";
    }
    out << "],\"retained_events\":" << bus.events().size()
        << ",\"sealed\":" << (bus.isSealed() ? "true" : "false")
        << ",\"vcs\":[";
    const std::vector<RnicBusVcSummary> vcs = bus.vcSummaries();
    for (std::size_t idx = 0; idx < vcs.size(); ++idx) {
        if (idx != 0) {
            out << ',';
        }
        out << "{\"crossings\":" << vcs[idx].crossings
            << ",\"injected_bytes\":" << vcs[idx].injected_bytes
            << ",\"injected_flits\":" << vcs[idx].injected_flits
            << ",\"link_flits\":" << vcs[idx].link_flits
            << ",\"vc\":" << jsonEscape(toString(vcs[idx].vc)) << "}";
    }
    out << "]}";
    return out.str();
}

}  // namespace simllm::rnic
