#include "simllm/rnic/rnic_cmodel_dpi.h"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

static_assert(
    sizeof(rnic_dpi_profile_params) == 304,
    "rnic_dpi_profile_params must stay 304 bytes with zero implicit padding");
static_assert(
    sizeof(rnic_dpi_config) == 80,
    "rnic_dpi_config must match 80-byte config layout");
static_assert(
    sizeof(rnic_dpi_config) == sizeof(rnic_cm_config),
    "rnic_dpi_config and rnic_cm_config sizes must match");
static_assert(
    sizeof(rnic_dpi_host_memory_config) == 32,
    "rnic_dpi_host_memory_config must stay 32 bytes");
static_assert(
    sizeof(rnic_dpi_host_memory_config) == sizeof(rnic_cm_host_memory_config),
    "rnic_dpi_host_memory_config and rnic_cm_host_memory_config sizes must match");
static_assert(
    sizeof(rnic_dpi_rx_service_config) == 48,
    "rnic_dpi_rx_service_config must stay 48 bytes");
static_assert(
    sizeof(rnic_dpi_rx_service_config) == sizeof(rnic_cm_rx_service_config),
    "rnic_dpi_rx_service_config and rnic_cm_rx_service_config sizes must match");
static_assert(
    sizeof(rnic_dpi_wqe) == 48,
    "rnic_dpi_wqe must stay 48 bytes with explicit trailing padding");
static_assert(
    sizeof(rnic_dpi_doorbell_batch) == 32,
    "rnic_dpi_doorbell_batch must stay 32 bytes");
static_assert(
    sizeof(rnic_dpi_packet) == 80,
    "rnic_dpi_packet must stay 80 bytes");
static_assert(
    sizeof(rnic_dpi_packet) == sizeof(rnic_cm_packet),
    "rnic_dpi_packet and rnic_cm_packet sizes must match");
static_assert(
    sizeof(rnic_dpi_rx_result) == 48,
    "rnic_dpi_rx_result must stay 48 bytes");
static_assert(
    sizeof(rnic_dpi_rx_result) == sizeof(rnic_cm_rx_result),
    "rnic_dpi_rx_result and rnic_cm_rx_result sizes must match");
static_assert(
    sizeof(rnic_dpi_event_info) == 24,
    "rnic_dpi_event_info must stay 24 bytes");
static_assert(
    sizeof(rnic_dpi_event_info) == sizeof(rnic_cm_event_info),
    "rnic_dpi_event_info and rnic_cm_event_info sizes must match");
static_assert(
    sizeof(rnic_dpi_cqe) == 72,
    "rnic_dpi_cqe must stay 72 bytes");
static_assert(
    sizeof(rnic_dpi_cqe) == sizeof(rnic_cm_cqe),
    "rnic_dpi_cqe and rnic_cm_cqe sizes must match");
static_assert(
    sizeof(rnic_dpi_counter_set) == 216,
    "rnic_dpi_counter_set must stay 216 bytes");
static_assert(
    sizeof(rnic_dpi_counter_set) == sizeof(rnic_cm_counter_set),
    "rnic_dpi_counter_set and rnic_cm_counter_set sizes must match");
static_assert(
    sizeof(rnic_dpi_nic_counter_set) == 392,
    "rnic_dpi_nic_counter_set must stay 392 bytes");
static_assert(
    sizeof(rnic_dpi_nic_counter_set) == sizeof(rnic_cm_nic_counter_set),
    "rnic_dpi_nic_counter_set and rnic_cm_nic_counter_set sizes must match");
static_assert(
    sizeof(rnic_dpi_memory_access_record) == 96,
    "rnic_dpi_memory_access_record must stay 96 bytes");
static_assert(
    sizeof(rnic_dpi_memory_access_record) == sizeof(rnic_cm_memory_access_record),
    "rnic_dpi_memory_access_record and rnic_cm_memory_access_record sizes must match");
static_assert(
    sizeof(rnic_dpi_metadata_accounting_set) == 64,
    "rnic_dpi_metadata_accounting_set must stay 64 bytes");
static_assert(
    sizeof(rnic_dpi_metadata_accounting_set)
        == sizeof(rnic_cm_metadata_accounting_set),
    "rnic_dpi_metadata_accounting_set and rnic_cm_metadata_accounting_set sizes must match");
static_assert(
    sizeof(rnic_dpi_replay_options) == 80,
    "rnic_dpi_replay_options must stay 80 bytes");
static_assert(
    sizeof(rnic_dpi_replay_report) == 56,
    "rnic_dpi_replay_report must stay 56 bytes");
static_assert(
    sizeof(rnic_dpi_step_record) == 632,
    "rnic_dpi_step_record must stay 632 bytes");

struct CounterDescriptor {
    const char* name;
    bool is_nic;
    std::size_t byte_offset;
    bool monotonic;
};

#define SIMLLM_DEV_COUNTER(field, mono) \
    { #field, false, offsetof(rnic_dpi_counter_set, field), mono }
#define SIMLLM_NIC_COUNTER(field, mono) \
    { #field, true, offsetof(rnic_dpi_nic_counter_set, field), mono }

constexpr CounterDescriptor kCounterTable[SIMLLM_RNIC_DPI_TOTAL_COUNTER_COUNT] = {
    SIMLLM_DEV_COUNTER(posted_wqes, true),
    SIMLLM_DEV_COUNTER(sq_full_rejections, true),
    SIMLLM_DEV_COUNTER(doorbells, true),
    SIMLLM_DEV_COUNTER(doorbelled_wqes, true),
    SIMLLM_DEV_COUNTER(network_submit_attempts, true),
    SIMLLM_DEV_COUNTER(network_accepted, true),
    SIMLLM_DEV_COUNTER(network_busy, true),
    SIMLLM_DEV_COUNTER(network_rejected, true),
    SIMLLM_DEV_COUNTER(network_delivered, true),
    SIMLLM_DEV_COUNTER(network_dropped, true),
    SIMLLM_DEV_COUNTER(cqes_visible, true),
    SIMLLM_DEV_COUNTER(cqes_polled, true),
    SIMLLM_DEV_COUNTER(cq_overruns, true),
    SIMLLM_DEV_COUNTER(sq_reclaimed_wqes, true),
    SIMLLM_DEV_COUNTER(sq_high_watermark, true),
    SIMLLM_DEV_COUNTER(cq_high_watermark, true),
    SIMLLM_DEV_COUNTER(tx_packets, true),
    SIMLLM_DEV_COUNTER(tx_payload_bytes, true),
    SIMLLM_DEV_COUNTER(tx_wire_bytes, true),
    SIMLLM_DEV_COUNTER(tx_window_stalls, true),
    SIMLLM_DEV_COUNTER(tx_pacer_stalls, true),
    SIMLLM_DEV_COUNTER(tx_inflight_wqes, false),
    SIMLLM_DEV_COUNTER(tx_inflight_bytes, false),
    SIMLLM_DEV_COUNTER(tx_packets_dropped, true),
    SIMLLM_DEV_COUNTER(tx_late_releases, true),
    SIMLLM_DEV_COUNTER(tx_inflight_packets, false),

    SIMLLM_NIC_COUNTER(packet_seq_err, true),
    SIMLLM_NIC_COUNTER(roce_adp_retrans, true),
    SIMLLM_NIC_COUNTER(roce_slow_restart_cnps, true),
    SIMLLM_NIC_COUNTER(local_ack_timeout_err, true),
    SIMLLM_NIC_COUNTER(rp_cnp_handled, true),
    SIMLLM_NIC_COUNTER(rp_cnp_ignored, true),
    SIMLLM_NIC_COUNTER(out_of_sequence, true),
    SIMLLM_NIC_COUNTER(duplicate_request, true),
    SIMLLM_NIC_COUNTER(rx_discards_phy, true),
    SIMLLM_NIC_COUNTER(rx_prio0_discards, true),
    SIMLLM_NIC_COUNTER(tx_pause_ctrl_phy, true),
    SIMLLM_NIC_COUNTER(tx_global_pause, true),
    SIMLLM_NIC_COUNTER(np_cnp_sent, true),
    SIMLLM_NIC_COUNTER(rx_write_requests, true),
    SIMLLM_NIC_COUNTER(rx_packets_phy, true),
    SIMLLM_NIC_COUNTER(rx_bytes_phy, true),
    SIMLLM_NIC_COUNTER(tx_packets_phy, true),
    SIMLLM_NIC_COUNTER(tx_bytes_phy, true),
    SIMLLM_NIC_COUNTER(np_ecn_marked_roce_packets, true),
    SIMLLM_NIC_COUNTER(rx_pause_ctrl_phy, true),
    SIMLLM_NIC_COUNTER(rx_global_pause, true),
    SIMLLM_NIC_COUNTER(rx_out_of_buffer, true),
    SIMLLM_NIC_COUNTER(outbound_pci_stalled_rd, true),
    SIMLLM_NIC_COUNTER(outbound_pci_stalled_wr, true),
    SIMLLM_NIC_COUNTER(rx_packets_offered, true),
    SIMLLM_NIC_COUNTER(rx_packets_delivered, true),
    SIMLLM_NIC_COUNTER(rx_discards_meter, true),
    SIMLLM_NIC_COUNTER(rx_discards_rate, true),
    SIMLLM_NIC_COUNTER(rx_discards_sequence, true),
    SIMLLM_NIC_COUNTER(rx_payload_bytes_delivered, true),
    SIMLLM_NIC_COUNTER(rx_ingress_occupancy_bytes, false),
    SIMLLM_NIC_COUNTER(rx_ingress_high_watermark_bytes, true),
    SIMLLM_NIC_COUNTER(tx_packets_retransmitted, true),
    SIMLLM_NIC_COUNTER(tx_recovery_episodes, true),
    SIMLLM_NIC_COUNTER(tx_timeouts, true),
    SIMLLM_NIC_COUNTER(tx_stale_terminals, true),
    SIMLLM_NIC_COUNTER(np_congestion_observed, true),
    SIMLLM_NIC_COUNTER(np_cnps_suppressed, true),
    SIMLLM_NIC_COUNTER(rp_current_rate_bps, false),
    SIMLLM_NIC_COUNTER(rp_min_rate_bps, false),
    SIMLLM_NIC_COUNTER(rp_alpha_ppm, false),
    SIMLLM_NIC_COUNTER(rp_rate_cuts, true),
    SIMLLM_NIC_COUNTER(rp_rate_increases, true),
    SIMLLM_NIC_COUNTER(roce_slow_restart, true),
    SIMLLM_NIC_COUNTER(roce_slow_restart_trans, true),
    SIMLLM_NIC_COUNTER(rp_target_rate_bps, false),
    SIMLLM_NIC_COUNTER(rp_recovery_stage, false),
    SIMLLM_NIC_COUNTER(rp_alpha_updates, true),
};

#undef SIMLLM_DEV_COUNTER
#undef SIMLLM_NIC_COUNTER

std::uint64_t readCounterAt(
    const CounterDescriptor& desc,
    const rnic_dpi_counter_set& dev,
    const rnic_dpi_nic_counter_set& nic) noexcept {
    const char* base = desc.is_nic
        ? reinterpret_cast<const char*>(&nic)
        : reinterpret_cast<const char*>(&dev);
    std::uint64_t value = 0;
    std::memcpy(&value, base + desc.byte_offset, sizeof(value));
    return value;
}

void copyBoundedName(char* dst, std::size_t cap, const char* src) noexcept {
    std::memset(dst, 0, cap);
    if (src == nullptr || cap == 0) {
        return;
    }
    const std::size_t len = std::strlen(src);
    const std::size_t n = len < cap - 1 ? len : cap - 1;
    std::memcpy(dst, src, n);
}

void toDpiProfileParams(
    const rnic_cm_profile& src,
    rnic_dpi_profile_params* dst) noexcept {
    std::memset(dst, 0, sizeof(*dst));
    dst->version = src.version;
    dst->derived_link_factor = src.derived_link_factor;
    dst->link_bps = src.link_bps;
    dst->goodput_bps = src.goodput_bps;
    dst->mtu_bytes = src.mtu_bytes;
    dst->wire_header_bytes = src.wire_header_bytes;
    dst->t_eff_ps = src.t_eff_ps;
    dst->wire_round_trip_floor_ps = src.wire_round_trip_floor_ps;
    dst->doorbell_service_ps = src.doorbell_service_ps;
    dst->wqe_fetch_service_ps = src.wqe_fetch_service_ps;
    dst->qpc_lookup_service_ps = src.qpc_lookup_service_ps;
    dst->scheduler_service_ps = src.scheduler_service_ps;
    dst->cqe_write_service_ps = src.cqe_write_service_ps;
    dst->sq_depth = src.sq_depth;
    dst->max_inflight_bytes = src.max_inflight_bytes;
    dst->max_inflight_packets = src.max_inflight_packets;
    dst->tx_pps_per_qp = src.tx_pps_per_qp;
    dst->tx_pps_per_nic = src.tx_pps_per_nic;
    dst->rx_pps_per_qp_rc = src.rx_pps_per_qp_rc;
    dst->rx_pps_per_qp_ud = src.rx_pps_per_qp_ud;
    dst->rx_pps_per_nic = src.rx_pps_per_nic;
    dst->rx_ingress_bytes = src.rx_ingress_bytes;
    dst->rx_drain_bps = src.rx_drain_bps;
    dst->internal_budget_bps = src.internal_budget_bps;
    dst->rto_ps = src.rto_ps;
    dst->cnp_min_interval_ps = src.cnp_min_interval_ps;
    dst->dcqcn_alpha_update_ps = src.dcqcn_alpha_update_ps;
    dst->dcqcn_rate_reduce_ps = src.dcqcn_rate_reduce_ps;
    dst->dcqcn_byte_reset = src.dcqcn_byte_reset;
    dst->dcqcn_rate_step_bps = src.dcqcn_rate_step_bps;
    dst->selective_repeat_window = src.selective_repeat_window;
    dst->loopback_priority = src.loopback_priority;
    dst->recovery = src.recovery;
    dst->ack_coalescing = src.ack_coalescing;
    dst->dcqcn_enabled = src.dcqcn_enabled;
    dst->ecn_stamp = src.ecn_stamp;
    dst->pfc_enabled = src.pfc_enabled;
    dst->global_pause_tx = src.global_pause_tx;
    dst->pause_propagates = src.pause_propagates;
    dst->firmware_counter_variant = src.firmware_counter_variant;
    dst->exact_wire_headers = src.exact_wire_headers;
    dst->np_cnp_threshold_bytes = src.np_cnp_threshold_bytes;
    dst->dcqcn_alpha_init_ppm = src.dcqcn_alpha_init_ppm;
    dst->dcqcn_alpha_gain_ppm = src.dcqcn_alpha_gain_ppm;
    dst->dcqcn_rate_increase_step_bps = src.dcqcn_rate_increase_step_bps;
    dst->dcqcn_rate_increase_interval_ps = src.dcqcn_rate_increase_interval_ps;
    dst->dcqcn_rate_floor_bps = src.dcqcn_rate_floor_bps;
}

void toCmProfile(
    const char* name,
    const char* derived_from,
    const rnic_dpi_profile_params& src,
    rnic_cm_profile* dst) noexcept {
    std::memset(dst, 0, sizeof(*dst));
    dst->version = src.version;
    dst->derived_link_factor = src.derived_link_factor;
    copyBoundedName(dst->name, SIMLLM_RNIC_CM_NAME_BYTES, name);
    copyBoundedName(
        dst->derived_from, SIMLLM_RNIC_CM_NAME_BYTES, derived_from);
    dst->link_bps = src.link_bps;
    dst->goodput_bps = src.goodput_bps;
    dst->mtu_bytes = src.mtu_bytes;
    dst->wire_header_bytes = src.wire_header_bytes;
    dst->t_eff_ps = src.t_eff_ps;
    dst->wire_round_trip_floor_ps = src.wire_round_trip_floor_ps;
    dst->doorbell_service_ps = src.doorbell_service_ps;
    dst->wqe_fetch_service_ps = src.wqe_fetch_service_ps;
    dst->qpc_lookup_service_ps = src.qpc_lookup_service_ps;
    dst->scheduler_service_ps = src.scheduler_service_ps;
    dst->cqe_write_service_ps = src.cqe_write_service_ps;
    dst->sq_depth = src.sq_depth;
    dst->max_inflight_bytes = src.max_inflight_bytes;
    dst->max_inflight_packets = src.max_inflight_packets;
    dst->tx_pps_per_qp = src.tx_pps_per_qp;
    dst->tx_pps_per_nic = src.tx_pps_per_nic;
    dst->rx_pps_per_qp_rc = src.rx_pps_per_qp_rc;
    dst->rx_pps_per_qp_ud = src.rx_pps_per_qp_ud;
    dst->rx_pps_per_nic = src.rx_pps_per_nic;
    dst->rx_ingress_bytes = src.rx_ingress_bytes;
    dst->rx_drain_bps = src.rx_drain_bps;
    dst->internal_budget_bps = src.internal_budget_bps;
    dst->rto_ps = src.rto_ps;
    dst->cnp_min_interval_ps = src.cnp_min_interval_ps;
    dst->dcqcn_alpha_update_ps = src.dcqcn_alpha_update_ps;
    dst->dcqcn_rate_reduce_ps = src.dcqcn_rate_reduce_ps;
    dst->dcqcn_byte_reset = src.dcqcn_byte_reset;
    dst->dcqcn_rate_step_bps = src.dcqcn_rate_step_bps;
    dst->selective_repeat_window = src.selective_repeat_window;
    dst->loopback_priority = src.loopback_priority;
    dst->recovery = src.recovery;
    dst->ack_coalescing = src.ack_coalescing;
    dst->dcqcn_enabled = src.dcqcn_enabled;
    dst->ecn_stamp = src.ecn_stamp;
    dst->pfc_enabled = src.pfc_enabled;
    dst->global_pause_tx = src.global_pause_tx;
    dst->pause_propagates = src.pause_propagates;
    dst->firmware_counter_variant = src.firmware_counter_variant;
    dst->exact_wire_headers = src.exact_wire_headers;
    dst->np_cnp_threshold_bytes = src.np_cnp_threshold_bytes;
    dst->dcqcn_alpha_init_ppm = src.dcqcn_alpha_init_ppm;
    dst->dcqcn_alpha_gain_ppm = src.dcqcn_alpha_gain_ppm;
    dst->dcqcn_rate_increase_step_bps = src.dcqcn_rate_increase_step_bps;
    dst->dcqcn_rate_increase_interval_ps = src.dcqcn_rate_increase_interval_ps;
    dst->dcqcn_rate_floor_bps = src.dcqcn_rate_floor_bps;
}

void toCmConfig(const rnic_dpi_config& src, rnic_cm_config* dst) noexcept {
    std::memset(dst, 0, sizeof(*dst));
    dst->version = src.version;
    dst->qpn = src.qpn;
    dst->source = src.source;
    dst->reserved0 = src.reserved0;
    dst->policy_context_token = src.policy_context_token;
    dst->sq_depth = src.sq_depth;
    dst->cq_depth = src.cq_depth;
    dst->packetization = src.packetization;
    dst->trace_enabled = src.trace_enabled;
    dst->receive = src.receive;
    dst->firmware_counter_variant = src.firmware_counter_variant;
    dst->congestion_control = src.congestion_control;
    dst->queue_pairs_per_port = src.queue_pairs_per_port;
    dst->receive_refinements = src.receive_refinements;
    dst->staged_dcqcn = src.staged_dcqcn;
    dst->max_inflight_wqes = src.max_inflight_wqes;
    dst->max_inflight_bytes = src.max_inflight_bytes;
    dst->mtu_bytes = src.mtu_bytes;
    dst->max_inflight_packets = src.max_inflight_packets;
}

void toCmRxService(
    const rnic_dpi_rx_service_config& src,
    rnic_cm_rx_service_config* dst) noexcept {
    std::memcpy(dst, &src, sizeof(*dst));
}

bool parseU64Strict(std::string_view text, std::uint64_t* out) noexcept {
    if (text.empty() || out == nullptr) {
        return false;
    }
    std::uint64_t value = 0;
    const auto res = std::from_chars(
        text.data(), text.data() + text.size(), value, 10);
    if (res.ec != std::errc{} || res.ptr != text.data() + text.size()) {
        return false;
    }
    *out = value;
    return true;
}

struct TraceLine {
    std::uint64_t line_number{0};
    std::string raw;
};

struct ParsedRecord {
    std::uint64_t timestamp_ps{0};
    std::string verb;
    std::vector<std::pair<std::string, std::string>> ordered_kv;
    std::map<std::string, std::string> kv;
};

bool parseTraceLine(
    const std::string& raw,
    bool allow_duplicate_keys,
    ParsedRecord* out) {
    if (out == nullptr) {
        return false;
    }
    *out = ParsedRecord{};
    std::vector<std::string> tokens;
    std::size_t pos = 0;
    while (pos < raw.size()) {
        while (pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\t')) {
            ++pos;
        }
        if (pos >= raw.size()) {
            break;
        }
        const std::size_t start = pos;
        while (pos < raw.size() && raw[pos] != ' ' && raw[pos] != '\t') {
            ++pos;
        }
        tokens.push_back(raw.substr(start, pos - start));
    }
    if (tokens.size() < 2) {
        return false;
    }
    if (!parseU64Strict(tokens[0], &out->timestamp_ps)) {
        return false;
    }
    out->verb = tokens[1];
    for (std::size_t idx = 2; idx < tokens.size(); ++idx) {
        const std::string& tok = tokens[idx];
        const std::size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= tok.size()) {
            return false;
        }
        const std::string key = tok.substr(0, eq);
        const std::string val = tok.substr(eq + 1);
        if (!allow_duplicate_keys && out->kv.find(key) != out->kv.end()) {
            return false;
        }
        out->ordered_kv.push_back(std::make_pair(key, val));
        out->kv[key] = val;
    }
    return true;
}

bool getRequiredU64(
    const ParsedRecord& rec,
    const char* key,
    std::uint64_t* out) noexcept {
    const auto it = rec.kv.find(key);
    if (it == rec.kv.end()) {
        return false;
    }
    return parseU64Strict(it->second, out);
}

bool getRequiredStr(
    const ParsedRecord& rec,
    const char* key,
    std::string* out) {
    const auto it = rec.kv.find(key);
    if (it == rec.kv.end() || out == nullptr) {
        return false;
    }
    *out = it->second;
    return true;
}

class ReplaySession {
public:
    ReplaySession(
        const char* trace_path,
        const rnic_dpi_replay_options* options,
        const char* caller_profile_name,
        const char* caller_derived_from,
        const rnic_dpi_profile_params* caller_profile) {
        std::memset(&report_, 0, sizeof(report_));
        std::memset(&last_counters_, 0, sizeof(last_counters_));
        std::memset(&last_nic_counters_, 0, sizeof(last_nic_counters_));
        last_counters_.version = SIMLLM_RNIC_CM_ABI_VERSION;
        last_nic_counters_.version = SIMLLM_RNIC_CM_ABI_VERSION;

        if (options != nullptr) {
            if (options->version != SIMLLM_RNIC_DPI_ABI_VERSION) {
                fail(
                    RNIC_CM_ERROR_ARGUMENT,
                    RNIC_DPI_DIFF_HEADER,
                    1,
                    "options.version",
                    SIMLLM_RNIC_DPI_ABI_VERSION,
                    options->version,
                    "unsupported rnic_dpi_replay_options version");
                return;
            }
            options_ = *options;
            has_options_ = true;
        }
        if (caller_profile != nullptr) {
            caller_profile_ = *caller_profile;
            has_caller_profile_ = true;
        }
        if (caller_profile_name != nullptr) {
            caller_profile_name_ = caller_profile_name;
        }
        if (caller_derived_from != nullptr) {
            caller_derived_from_ = caller_derived_from;
        }

        if (trace_path == nullptr || trace_path[0] == '\0') {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_IO,
                1,
                "trace_path",
                1,
                0,
                "trace_path must be non-empty");
            return;
        }
        std::ifstream input(trace_path, std::ios::binary);
        if (!input.is_open()) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_IO,
                1,
                "trace_path",
                1,
                0,
                "unable to open trace file");
            return;
        }

        std::string line;
        std::uint64_t physical_line = 0;
        while (std::getline(input, line)) {
            ++physical_line;
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            std::size_t first_non_ws = 0;
            while (first_non_ws < line.size()
                   && (line[first_non_ws] == ' ' || line[first_non_ws] == '\t')) {
                ++first_non_ws;
            }
            if (first_non_ws == line.size() || line[first_non_ws] == '#') {
                continue;
            }
            lines_.push_back(TraceLine{physical_line, line});
        }
        if (lines_.empty()) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_HEADER,
                1,
                "create",
                1,
                0,
                "trace file contains no records");
        }
    }

    ~ReplaySession() {
        if (endpoint_ != nullptr) {
            rnic_dpi_destroy(endpoint_);
            endpoint_ = nullptr;
        }
    }

    const rnic_dpi_replay_report& report() const noexcept { return report_; }
    const rnic_dpi_counter_set& counters() const noexcept {
        return last_counters_;
    }
    const rnic_dpi_nic_counter_set& nicCounters() const noexcept {
        return last_nic_counters_;
    }
    const char* diffField() const noexcept { return diff_field_.c_str(); }
    const char* diffMessage() const noexcept { return diff_message_.c_str(); }

    int32_t step(
        rnic_dpi_step_record* out_step,
        rnic_dpi_replay_report* out_report) {
        if (out_step != nullptr) {
            std::memset(out_step, 0, sizeof(*out_step));
        }
        if (failed_) {
            if (out_report != nullptr) {
                *out_report = report_;
            }
            return static_cast<int32_t>(report_.status);
        }
        if (cursor_ >= lines_.size()) {
            if (out_step != nullptr) {
                out_step->line_number = last_line_number_;
                out_step->timestamp_ps = last_step_timestamp_ps_;
                out_step->op_kind = RNIC_DPI_OP_NONE;
                out_step->at_eof = 1u;
                out_step->counters = last_counters_;
                out_step->nic_counters = last_nic_counters_;
            }
            if (out_report != nullptr) {
                *out_report = report_;
            }
            return RNIC_CM_OK;
        }

        const TraceLine& tl = lines_[cursor_];
        ParsedRecord rec;
        const bool is_counter_line_hint =
            tl.raw.find(" counter ") != std::string::npos
            || tl.raw.find(" counters ") != std::string::npos;
        if (!parseTraceLine(tl.raw, is_counter_line_hint, &rec)) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                tl.line_number,
                "syntax",
                0,
                0,
                "malformed trace line");
            if (out_report != nullptr) {
                *out_report = report_;
            }
            return static_cast<int32_t>(report_.status);
        }

        uint32_t op_kind = RNIC_DPI_OP_NONE;
        executeRecord(tl.line_number, rec, &op_kind);
        if (!failed_) {
            ++cursor_;
            ++report_.lines_replayed;
            last_line_number_ = tl.line_number;
            last_step_timestamp_ps_ = rec.timestamp_ps;
            if (out_step != nullptr) {
                out_step->line_number = tl.line_number;
                out_step->timestamp_ps = rec.timestamp_ps;
                out_step->op_kind = op_kind;
                out_step->at_eof = 0u;
                out_step->counters = last_counters_;
                out_step->nic_counters = last_nic_counters_;
            }
        }
        if (out_report != nullptr) {
            *out_report = report_;
        }
        return static_cast<int32_t>(report_.status);
    }

    int32_t compareDut(
        std::uint64_t dut_timestamp_ps,
        const rnic_dpi_counter_set* dut_counters,
        const rnic_dpi_nic_counter_set* dut_nic_counters,
        rnic_dpi_replay_report* out_report) {
        if (failed_) {
            if (out_report != nullptr) {
                *out_report = report_;
            }
            return static_cast<int32_t>(report_.status);
        }
        if (last_line_number_ == 0) {
            return RNIC_CM_ERROR_STATE;
        }
        if (dut_timestamp_ps != last_step_timestamp_ps_) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_TIMESTAMP,
                last_line_number_,
                "timestamp_ps",
                last_step_timestamp_ps_,
                dut_timestamp_ps,
                "DUT transaction timestamp diverged from golden trace");
            if (out_report != nullptr) {
                *out_report = report_;
            }
            return static_cast<int32_t>(report_.status);
        }
        if (dut_counters != nullptr || dut_nic_counters != nullptr) {
            const rnic_dpi_counter_set& cmp_dev =
                dut_counters != nullptr ? *dut_counters : last_counters_;
            const rnic_dpi_nic_counter_set& cmp_nic =
                dut_nic_counters != nullptr ? *dut_nic_counters
                                            : last_nic_counters_;
            for (std::uint32_t i = 0; i < SIMLLM_RNIC_DPI_TOTAL_COUNTER_COUNT;
                 ++i) {
                const CounterDescriptor& desc = kCounterTable[i];
                if (desc.is_nic && dut_nic_counters == nullptr) {
                    continue;
                }
                if (!desc.is_nic && dut_counters == nullptr) {
                    continue;
                }
                const std::uint64_t expected_val =
                    readCounterAt(desc, last_counters_, last_nic_counters_);
                const std::uint64_t actual_val =
                    readCounterAt(desc, cmp_dev, cmp_nic);
                ++report_.counter_checks_performed;
                if (expected_val != actual_val) {
                    fail(
                        RNIC_CM_ERROR_STATE,
                        RNIC_DPI_DIFF_COUNTER,
                        last_line_number_,
                        desc.name,
                        expected_val,
                        actual_val,
                        std::string("DUT counter diverged on ") + desc.name);
                    if (out_report != nullptr) {
                        *out_report = report_;
                    }
                    return static_cast<int32_t>(report_.status);
                }
            }
        }
        if (out_report != nullptr) {
            *out_report = report_;
        }
        return RNIC_CM_OK;
    }

private:
    void fail(
        uint32_t status,
        uint32_t diff_kind,
        std::uint64_t line_number,
        const char* field,
        std::uint64_t expected_val,
        std::uint64_t actual_val,
        const std::string& msg) {
        if (failed_) {
            return;
        }
        failed_ = true;
        report_.status = status;
        report_.diff_kind = diff_kind;
        report_.first_diff_line = line_number;
        report_.expected_value = expected_val;
        report_.actual_value = actual_val;
        diff_field_ = field != nullptr ? field : "";
        diff_message_ = msg;
    }

    bool checkStimulusTimestamp(
        std::uint64_t line_no,
        std::uint64_t now_ps) {
        if (now_ps < last_stimulus_ps_) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_TIMESTAMP,
                line_no,
                "timestamp_ps",
                last_stimulus_ps_,
                now_ps,
                "non-monotonic stimulus timestamp in trace");
            return false;
        }
        last_stimulus_ps_ = now_ps;
        return true;
    }

    bool ensureNoUnclosedCqeRun(
        std::uint64_t line_no,
        const std::string& verb) {
        if (pending_cqe_run_ != 0 && verb != "cqe" && verb != "poll") {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_MISSING_TRANSITION,
                line_no,
                "poll",
                pending_cqe_run_,
                0,
                "cqe transition block was not closed by a matching poll line");
            return false;
        }
        return true;
    }

    bool refreshAndVerifyCounters(
        std::uint64_t line_no,
        const std::function<bool(
            const rnic_dpi_counter_set&,
            const rnic_dpi_nic_counter_set&,
            const char**,
            std::uint64_t*,
            std::uint64_t*)>& step_predicate) {
        rnic_dpi_counter_set cur_dev{};
        rnic_dpi_nic_counter_set cur_nic{};
        if (rnic_dpi_counters(endpoint_, &cur_dev) != RNIC_CM_OK
            || rnic_dpi_nic_counters(endpoint_, &cur_nic) != RNIC_CM_OK) {
            fail(
                RNIC_CM_ERROR_INTERNAL,
                RNIC_DPI_DIFF_COUNTER,
                line_no,
                "rnic_dpi_counters",
                0,
                1,
                "failed to query DPI-C counters");
            return false;
        }
        if (has_counter_baseline_) {
            for (std::uint32_t i = 0; i < SIMLLM_RNIC_DPI_TOTAL_COUNTER_COUNT;
                 ++i) {
                const CounterDescriptor& desc = kCounterTable[i];
                const std::uint64_t prev_val =
                    readCounterAt(desc, last_counters_, last_nic_counters_);
                const std::uint64_t cur_val =
                    readCounterAt(desc, cur_dev, cur_nic);
                ++report_.counter_checks_performed;
                if (desc.monotonic && cur_val < prev_val) {
                    fail(
                        RNIC_CM_ERROR_STATE,
                        RNIC_DPI_DIFF_COUNTER,
                        line_no,
                        desc.name,
                        prev_val,
                        cur_val,
                        std::string("monotonic counter regressed: ")
                            + desc.name);
                    return false;
                }
            }
        }
        if (cur_nic.np_ecn_marked_roce_packets != 0
            || cur_nic.rx_out_of_buffer != 0) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_COUNTER,
                line_no,
                "inert_nic_counters",
                0,
                cur_nic.np_ecn_marked_roce_packets + cur_nic.rx_out_of_buffer,
                "inert NIC counters moved away from zero");
            return false;
        }
        const std::uint64_t rx_partition = cur_nic.rx_packets_delivered
            + cur_nic.rx_discards_meter + cur_nic.rx_discards_rate
            + cur_nic.rx_discards_sequence + cur_nic.duplicate_request;
        if (cur_nic.rx_packets_offered != rx_partition) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_COUNTER,
                line_no,
                "rx_packets_offered",
                rx_partition,
                cur_nic.rx_packets_offered,
                "offered receive packets do not partition cleanly");
            return false;
        }
        if (step_predicate) {
            const char* failed_field = "counter";
            std::uint64_t exp_val = 0;
            std::uint64_t act_val = 0;
            if (!step_predicate(
                    cur_dev, cur_nic, &failed_field, &exp_val, &act_val)) {
                fail(
                    RNIC_CM_ERROR_STATE,
                    RNIC_DPI_DIFF_COUNTER,
                    line_no,
                    failed_field,
                    exp_val,
                    act_val,
                    std::string("per-transaction counter delta failed on ")
                        + failed_field);
                return false;
            }
        }
        last_counters_ = cur_dev;
        last_nic_counters_ = cur_nic;
        has_counter_baseline_ = true;
        return true;
    }

    bool nextLineIsRxService() const {
        if (cursor_ + 1 >= lines_.size()) {
            return false;
        }
        ParsedRecord peek;
        if (!parseTraceLine(lines_[cursor_ + 1].raw, false, &peek)) {
            return false;
        }
        return peek.verb == "rx_service";
    }

    void executeCreate(std::uint64_t line_no, const ParsedRecord& rec) {
        if (cursor_ != 0 || created_ || awaiting_rx_service_) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_HEADER,
                line_no,
                "create",
                1,
                line_no,
                "create record may only appear once on the first trace line");
            return;
        }
        if (rec.timestamp_ps != 0) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_TIMESTAMP,
                line_no,
                "timestamp_ps",
                0,
                rec.timestamp_ps,
                "create record must sit at timestamp 0");
            return;
        }
        if (rec.kv.size() != 6) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "create",
                6,
                rec.kv.size(),
                "create record must carry 6 header attributes");
            return;
        }
        std::string profile_name;
        std::string expected_sha256;
        std::uint64_t sq_depth = 0;
        std::uint64_t cq_depth = 0;
        std::uint64_t qpn = 0;
        std::uint64_t packetization = 0;
        if (!getRequiredStr(rec, "profile", &profile_name)
            || !getRequiredStr(rec, "sha256", &expected_sha256)
            || !getRequiredU64(rec, "sq_depth", &sq_depth)
            || !getRequiredU64(rec, "cq_depth", &cq_depth)
            || !getRequiredU64(rec, "qpn", &qpn)
            || !getRequiredU64(rec, "packetization", &packetization)
            || packetization > 1 || sq_depth == 0 || cq_depth == 0
            || qpn == 0) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "create",
                0,
                1,
                "invalid create attributes");
            return;
        }

        rnic_cm_profile cm_prof{};
        if (has_options_ && options_.use_caller_profile != 0) {
            if (!has_caller_profile_) {
                fail(
                    RNIC_CM_ERROR_ARGUMENT,
                    RNIC_DPI_DIFF_HEADER,
                    line_no,
                    "caller_profile",
                    1,
                    0,
                    "use_caller_profile set without caller_profile");
                return;
            }
            const char* eff_name = !caller_profile_name_.empty()
                ? caller_profile_name_.c_str()
                : profile_name.c_str();
            toCmProfile(
                eff_name,
                caller_derived_from_.c_str(),
                caller_profile_,
                &cm_prof);
            pending_profile_params_ = caller_profile_;
            pending_profile_name_ = eff_name;
            pending_derived_from_ = caller_derived_from_;
            use_custom_profile_ = true;
        } else {
            if (rnic_cm_profile_preset(profile_name.c_str(), &cm_prof)
                != RNIC_CM_OK) {
                fail(
                    RNIC_CM_ERROR_ARGUMENT,
                    RNIC_DPI_DIFF_HEADER,
                    line_no,
                    "profile",
                    0,
                    1,
                    "unknown preset profile in create header");
                return;
            }
            toDpiProfileParams(cm_prof, &pending_profile_params_);
            pending_profile_name_ = profile_name;
            pending_derived_from_.clear();
            use_custom_profile_ = false;
        }

        char actual_sha256[65];
        std::memset(actual_sha256, 0, sizeof(actual_sha256));
        if (rnic_cm_profile_sha256(&cm_prof, actual_sha256, sizeof(actual_sha256))
            != RNIC_CM_OK) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_HEADER,
                line_no,
                "sha256",
                0,
                1,
                "invalid profile parameters for sha256 computation");
            return;
        }
        if (expected_sha256 != actual_sha256) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_HEADER,
                line_no,
                "sha256",
                0,
                1,
                "create profile sha256 does not match golden profile");
            return;
        }

        std::memset(&pending_config_, 0, sizeof(pending_config_));
        pending_config_.version = SIMLLM_RNIC_CM_ABI_VERSION;
        pending_config_.qpn = static_cast<std::uint32_t>(qpn);
        pending_config_.source = 0;
        pending_config_.policy_context_token = 1;
        pending_config_.sq_depth = sq_depth;
        pending_config_.cq_depth = cq_depth;
        pending_config_.packetization = static_cast<std::uint8_t>(packetization);
        pending_config_.trace_enabled = 0;

        if (has_options_ && options_.has_config_overrides != 0) {
            pending_config_.source =
                static_cast<std::uint32_t>(options_.source);
            pending_config_.policy_context_token =
                options_.policy_context_token != 0
                ? options_.policy_context_token
                : 1;
            pending_config_.receive = options_.receive;
            pending_config_.firmware_counter_variant =
                options_.firmware_counter_variant;
            pending_config_.congestion_control = options_.congestion_control;
            pending_config_.queue_pairs_per_port = options_.queue_pairs_per_port;
            pending_config_.receive_refinements = options_.receive_refinements;
            pending_config_.staged_dcqcn = options_.staged_dcqcn;
            pending_config_.max_inflight_wqes = options_.max_inflight_wqes;
            pending_config_.max_inflight_bytes = options_.max_inflight_bytes;
            pending_config_.mtu_bytes = options_.mtu_bytes;
            pending_config_.max_inflight_packets =
                options_.max_inflight_packets;
        }

        ++report_.transactions_compared;
        if (nextLineIsRxService()) {
            pending_config_.receive = 1;
            awaiting_rx_service_ = true;
            return;
        }

        endpoint_ = use_custom_profile_
            ? rnic_dpi_create(
                  pending_profile_name_.c_str(),
                  pending_derived_from_.c_str(),
                  &pending_profile_params_,
                  &pending_config_)
            : rnic_dpi_create_preset(
                  pending_profile_name_.c_str(), &pending_config_);
        if (endpoint_ == nullptr) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_HEADER,
                line_no,
                "rnic_dpi_create",
                1,
                0,
                "endpoint construction failed on create header");
            return;
        }
        created_ = true;
        refreshAndVerifyCounters(
            line_no,
            [](const rnic_dpi_counter_set& dev,
               const rnic_dpi_nic_counter_set& nic,
               const char** field,
               std::uint64_t* exp_v,
               std::uint64_t* act_v) {
                if (dev.posted_wqes != 0 || dev.cqes_polled != 0
                    || nic.rx_packets_offered != 0) {
                    *field = "posted_wqes";
                    *exp_v = 0;
                    *act_v = dev.posted_wqes;
                    return false;
                }
                return true;
            });
    }

    void executeRxService(std::uint64_t line_no, const ParsedRecord& rec) {
        if (!awaiting_rx_service_ || created_) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_HEADER,
                line_no,
                "rx_service",
                0,
                1,
                "rx_service record must immediately follow create");
            return;
        }
        if (rec.timestamp_ps != 0) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_TIMESTAMP,
                line_no,
                "timestamp_ps",
                0,
                rec.timestamp_ps,
                "rx_service record must sit at timestamp 0");
            return;
        }
        std::string mode;
        std::string ready;
        std::uint64_t version = 0;
        std::uint64_t beat_bytes = 0;
        std::uint64_t period_ps = 0;
        std::uint64_t phase_ps = 0;
        std::uint64_t token_capacity_bytes = 0;
        if (rec.kv.size() != 7
            || !getRequiredStr(rec, "mode", &mode)
            || !getRequiredStr(rec, "ready", &ready)
            || !getRequiredU64(rec, "version", &version)
            || !getRequiredU64(rec, "beat_bytes", &beat_bytes)
            || !getRequiredU64(rec, "period_ps", &period_ps)
            || !getRequiredU64(rec, "phase_ps", &phase_ps)
            || !getRequiredU64(
                   rec, "token_capacity_bytes", &token_capacity_bytes)
            || mode != "serialized_packet_beats"
            || ready != "continuous") {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "rx_service",
                0,
                1,
                "invalid rx_service attributes");
            return;
        }

        rnic_dpi_rx_service_config svc{};
        svc.version = static_cast<std::uint32_t>(version);
        svc.mode = RNIC_CM_RX_SERVICE_SERIALIZED_PACKET_BEATS;
        svc.ready_semantics = RNIC_CM_RX_READY_CONTINUOUS;
        svc.beat_bytes = beat_bytes;
        svc.period_ps = period_ps;
        svc.phase_ps = phase_ps;
        svc.token_capacity_bytes = token_capacity_bytes;

        endpoint_ = use_custom_profile_
            ? rnic_dpi_create_with_rx_service(
                  pending_profile_name_.c_str(),
                  pending_derived_from_.c_str(),
                  &pending_profile_params_,
                  &pending_config_,
                  &svc)
            : rnic_dpi_create_preset_with_rx_service(
                  pending_profile_name_.c_str(), &pending_config_, &svc);
        if (endpoint_ == nullptr) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_HEADER,
                line_no,
                "rnic_dpi_create_with_rx_service",
                1,
                0,
                "endpoint construction failed on rx_service header");
            return;
        }
        awaiting_rx_service_ = false;
        created_ = true;
        ++report_.transactions_compared;
        refreshAndVerifyCounters(line_no, nullptr);
    }

    void executePost(std::uint64_t line_no, const ParsedRecord& rec) {
        if (!checkStimulusTimestamp(line_no, rec.timestamp_ps)) {
            return;
        }
        std::uint64_t wr_id = 0;
        std::uint64_t bytes = 0;
        std::uint64_t sge = 0;
        std::uint64_t signaled = 0;
        std::uint64_t dest = 0;
        std::string exp_status;
        std::uint64_t exp_wqe = 0;
        std::uint64_t exp_seq = 0;
        std::uint64_t opcode = 0;
        const bool has_opcode = rec.kv.find("opcode") != rec.kv.end();
        const std::size_t expected_kv_count = has_opcode ? 9u : 8u;
        if (rec.kv.size() != expected_kv_count
            || !getRequiredU64(rec, "wr_id", &wr_id)
            || !getRequiredU64(rec, "bytes", &bytes)
            || !getRequiredU64(rec, "sge", &sge)
            || !getRequiredU64(rec, "signaled", &signaled)
            || !getRequiredU64(rec, "dest", &dest)
            || (has_opcode && !getRequiredU64(rec, "opcode", &opcode))
            || !getRequiredStr(rec, "status", &exp_status)
            || !getRequiredU64(rec, "wqe", &exp_wqe)
            || !getRequiredU64(rec, "seq", &exp_seq)
            || signaled > 1 || opcode > RNIC_CM_OPCODE_UD_SEND_WITH_IMM) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "post",
                0,
                1,
                "invalid post record attributes");
            return;
        }

        const std::uint64_t prev_posted = last_counters_.posted_wqes;
        const std::uint64_t prev_sq_full = last_counters_.sq_full_rejections;

        rnic_dpi_wqe wqe{};
        wqe.wr_id = wr_id;
        wqe.payload_bytes = bytes;
        wqe.sge_count = static_cast<std::uint32_t>(sge);
        wqe.destination = static_cast<std::uint32_t>(dest);
        wqe.signaled = static_cast<std::uint8_t>(signaled);
        wqe.opcode = static_cast<std::uint8_t>(opcode);

        std::uint64_t act_wqe = 0;
        const int32_t rc =
            rnic_dpi_post(endpoint_, &wqe, rec.timestamp_ps, &act_wqe);
        const char* act_status = rc == RNIC_CM_OK
            ? "accepted"
            : (rc == RNIC_CM_ERROR_SQ_FULL ? "sq_full" : "fatal");
        if (exp_status != act_status) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_STATUS,
                line_no,
                "status",
                exp_status == "accepted" ? 0 : 1,
                static_cast<std::uint64_t>(rc),
                "post status diverged");
            return;
        }
        if (act_wqe != exp_wqe) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "wqe",
                exp_wqe,
                act_wqe,
                "post wqe_id diverged");
            return;
        }
        const std::uint64_t act_seq =
            rc == RNIC_CM_OK ? (prev_posted + 1) : 0;
        if (act_seq != exp_seq) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "seq",
                exp_seq,
                act_seq,
                "post sq_sequence diverged");
            return;
        }
        ++report_.transactions_compared;
        refreshAndVerifyCounters(
            line_no,
            [rc, prev_posted, prev_sq_full](
                const rnic_dpi_counter_set& dev,
                const rnic_dpi_nic_counter_set&,
                const char** field,
                std::uint64_t* exp_v,
                std::uint64_t* act_v) {
                if (rc == RNIC_CM_OK) {
                    if (dev.posted_wqes != prev_posted + 1) {
                        *field = "posted_wqes";
                        *exp_v = prev_posted + 1;
                        *act_v = dev.posted_wqes;
                        return false;
                    }
                    if (dev.sq_full_rejections != prev_sq_full) {
                        *field = "sq_full_rejections";
                        *exp_v = prev_sq_full;
                        *act_v = dev.sq_full_rejections;
                        return false;
                    }
                } else if (rc == RNIC_CM_ERROR_SQ_FULL) {
                    if (dev.sq_full_rejections != prev_sq_full + 1) {
                        *field = "sq_full_rejections";
                        *exp_v = prev_sq_full + 1;
                        *act_v = dev.sq_full_rejections;
                        return false;
                    }
                }
                return true;
            });
    }

    void executeDoorbell(std::uint64_t line_no, const ParsedRecord& rec) {
        if (!checkStimulusTimestamp(line_no, rec.timestamp_ps)) {
            return;
        }
        std::uint64_t exp_batch = 0;
        std::uint64_t exp_wqes = 0;
        std::uint64_t exp_obs = 0;
        if (rec.kv.size() != 3
            || !getRequiredU64(rec, "batch", &exp_batch)
            || !getRequiredU64(rec, "wqes", &exp_wqes)
            || !getRequiredU64(rec, "observed_at_ps", &exp_obs)) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "doorbell",
                0,
                1,
                "invalid doorbell attributes");
            return;
        }
        const std::uint64_t prev_db = last_counters_.doorbells;
        const std::uint64_t prev_db_wqes = last_counters_.doorbelled_wqes;

        rnic_dpi_doorbell_batch batch{};
        const int32_t rc =
            rnic_dpi_doorbell(endpoint_, rec.timestamp_ps, &batch);
        if (rc != RNIC_CM_OK) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_STATUS,
                line_no,
                "doorbell",
                RNIC_CM_OK,
                static_cast<std::uint64_t>(rc),
                "doorbell call failed");
            return;
        }
        if (batch.observed_at_ps != exp_obs) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_TIMESTAMP,
                line_no,
                "observed_at_ps",
                exp_obs,
                batch.observed_at_ps,
                "doorbell observed_at_ps diverged");
            return;
        }
        if (batch.batch_id != exp_batch) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "batch",
                exp_batch,
                batch.batch_id,
                "doorbell batch_id diverged");
            return;
        }
        if (batch.wqe_count != exp_wqes) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "wqes",
                exp_wqes,
                batch.wqe_count,
                "doorbell wqe_count diverged");
            return;
        }
        ++report_.transactions_compared;
        refreshAndVerifyCounters(
            line_no,
            [prev_db, prev_db_wqes, exp_wqes](
                const rnic_dpi_counter_set& dev,
                const rnic_dpi_nic_counter_set&,
                const char** field,
                std::uint64_t* exp_v,
                std::uint64_t* act_v) {
                const std::uint64_t expected_db =
                    exp_wqes > 0 ? (prev_db + 1) : prev_db;
                if (dev.doorbells != expected_db) {
                    *field = "doorbells";
                    *exp_v = expected_db;
                    *act_v = dev.doorbells;
                    return false;
                }
                if (dev.doorbelled_wqes != prev_db_wqes + exp_wqes) {
                    *field = "doorbelled_wqes";
                    *exp_v = prev_db_wqes + exp_wqes;
                    *act_v = dev.doorbelled_wqes;
                    return false;
                }
                return true;
            });
    }

    void executeRxPacket(std::uint64_t line_no, const ParsedRecord& rec) {
        if (!checkStimulusTimestamp(line_no, rec.timestamp_ps)) {
            return;
        }
        const auto status_it = rec.kv.find("status");
        if (status_it != rec.kv.end()) {
            std::uint64_t psn = 0;
            if (rec.kv.size() != 2 || status_it->second != "unsupported"
                || !getRequiredU64(rec, "psn", &psn)) {
                fail(
                    RNIC_CM_ERROR_ARGUMENT,
                    RNIC_DPI_DIFF_PARSE,
                    line_no,
                    "rx_packet",
                    0,
                    1,
                    "invalid unsupported rx_packet record");
                return;
            }
            rnic_dpi_packet pkt{};
            pkt.kind = RNIC_CM_PACKET_DATA;
            pkt.service = RNIC_CM_SERVICE_RC;
            pkt.psn = static_cast<std::uint32_t>(psn);
            pkt.payload_bytes = 64;
            pkt.wire_bytes = 128;
            rnic_dpi_rx_result res{};
            const int32_t rc =
                rnic_dpi_rx_packet(endpoint_, &pkt, rec.timestamp_ps, &res);
            if (rc != RNIC_CM_ERROR_UNSUPPORTED) {
                fail(
                    RNIC_CM_ERROR_STATE,
                    RNIC_DPI_DIFF_STATUS,
                    line_no,
                    "status",
                    RNIC_CM_ERROR_UNSUPPORTED,
                    static_cast<std::uint64_t>(rc),
                    "expected unsupported rx_packet refusal");
                return;
            }
            ++report_.transactions_compared;
            refreshAndVerifyCounters(line_no, nullptr);
            return;
        }

        std::uint64_t qpn = 0;
        std::uint64_t psn = 0;
        std::uint64_t bytes = 0;
        std::uint64_t wire = 0;
        std::uint64_t service = 0;
        std::uint64_t exp_outcome = 0;
        std::uint64_t exp_reply = 0;
        std::uint64_t exp_occupancy = 0;
        const bool has_cnp_key = rec.kv.find("cnp") != rec.kv.end();
        std::uint64_t exp_cnp = 0;
        const bool has_last_key = rec.kv.find("last") != rec.kv.end();
        std::uint64_t last_flag =
            has_options_ ? options_.default_rx_last_of_message : 0;
        const std::size_t expected_keys =
            8u + (has_cnp_key ? 1u : 0u) + (has_last_key ? 1u : 0u);
        if (rec.kv.size() != expected_keys
            || !getRequiredU64(rec, "qpn", &qpn)
            || !getRequiredU64(rec, "psn", &psn)
            || !getRequiredU64(rec, "bytes", &bytes)
            || !getRequiredU64(rec, "wire", &wire)
            || !getRequiredU64(rec, "service", &service)
            || !getRequiredU64(rec, "outcome", &exp_outcome)
            || !getRequiredU64(rec, "reply", &exp_reply)
            || !getRequiredU64(rec, "occupancy", &exp_occupancy)
            || (has_cnp_key && (!getRequiredU64(rec, "cnp", &exp_cnp) || exp_cnp > 1))
            || (has_last_key
                && (!getRequiredU64(rec, "last", &last_flag) || last_flag > 1))
            || service > 1 || exp_reply > 1) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "rx_packet",
                0,
                1,
                "invalid rx_packet attributes");
            return;
        }

        const std::uint64_t prev_offered = last_nic_counters_.rx_packets_offered;
        const std::uint64_t prev_cnp_sent = last_nic_counters_.np_cnp_sent;

        rnic_dpi_packet pkt{};
        pkt.kind = RNIC_CM_PACKET_DATA;
        pkt.qpn = static_cast<std::uint32_t>(qpn);
        pkt.psn = static_cast<std::uint32_t>(psn);
        pkt.payload_bytes = bytes;
        pkt.wire_bytes = wire;
        pkt.service = static_cast<std::uint8_t>(service);
        pkt.last_of_message = static_cast<std::uint8_t>(last_flag != 0 ? 1 : 0);

        rnic_dpi_rx_result res{};
        const int32_t rc =
            rnic_dpi_rx_packet(endpoint_, &pkt, rec.timestamp_ps, &res);
        if (rc != RNIC_CM_OK) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_STATUS,
                line_no,
                "rx_packet",
                RNIC_CM_OK,
                static_cast<std::uint64_t>(rc),
                "rx_packet failed unexpectedly");
            return;
        }
        if (res.outcome != exp_outcome) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "outcome",
                exp_outcome,
                res.outcome,
                "rx_packet outcome diverged");
            return;
        }
        if (res.has_reply != exp_reply) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "reply",
                exp_reply,
                res.has_reply,
                "rx_packet reply flag diverged");
            return;
        }
        if (has_cnp_key && res.has_cnp != exp_cnp) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "cnp",
                exp_cnp,
                res.has_cnp,
                "rx_packet cnp flag diverged");
            return;
        }
        if (res.ingress_occupancy_bytes != exp_occupancy) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "occupancy",
                exp_occupancy,
                res.ingress_occupancy_bytes,
                "rx_packet ingress occupancy diverged");
            return;
        }
        ++report_.transactions_compared;
        refreshAndVerifyCounters(
            line_no,
            [prev_offered, prev_cnp_sent, exp_occupancy, has_cnp_key, exp_cnp](
                const rnic_dpi_counter_set&,
                const rnic_dpi_nic_counter_set& nic,
                const char** field,
                std::uint64_t* exp_v,
                std::uint64_t* act_v) {
                if (nic.rx_packets_offered != prev_offered + 1) {
                    *field = "rx_packets_offered";
                    *exp_v = prev_offered + 1;
                    *act_v = nic.rx_packets_offered;
                    return false;
                }
                if (nic.rx_ingress_occupancy_bytes != exp_occupancy) {
                    *field = "rx_ingress_occupancy_bytes";
                    *exp_v = exp_occupancy;
                    *act_v = nic.rx_ingress_occupancy_bytes;
                    return false;
                }
                if (has_cnp_key && nic.np_cnp_sent != prev_cnp_sent + exp_cnp) {
                    *field = "np_cnp_sent";
                    *exp_v = prev_cnp_sent + exp_cnp;
                    *act_v = nic.np_cnp_sent;
                    return false;
                }
                return true;
            });
    }

    void executeRxTransport(std::uint64_t line_no, const ParsedRecord& rec) {
        if (!checkStimulusTimestamp(line_no, rec.timestamp_ps)) {
            return;
        }
        std::uint64_t kind = 0;
        std::uint64_t qpn = 0;
        std::uint64_t psn = 0;
        std::string status;
        if (rec.kv.size() != 4
            || !getRequiredU64(rec, "kind", &kind)
            || !getRequiredU64(rec, "qpn", &qpn)
            || !getRequiredU64(rec, "psn", &psn)
            || !getRequiredStr(rec, "status", &status)
            || (kind != RNIC_CM_PACKET_ACK && kind != RNIC_CM_PACKET_NAK)
            || status != "ok") {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "rx_transport",
                0,
                1,
                "invalid rx_transport attributes");
            return;
        }
        rnic_dpi_packet pkt{};
        pkt.kind = static_cast<std::uint8_t>(kind);
        pkt.qpn = static_cast<std::uint32_t>(qpn);
        pkt.psn = static_cast<std::uint32_t>(psn);
        rnic_dpi_rx_result res{};
        const int32_t rc =
            rnic_dpi_rx_packet(endpoint_, &pkt, rec.timestamp_ps, &res);
        if (rc != RNIC_CM_OK) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_STATUS,
                line_no,
                "rx_transport",
                RNIC_CM_OK,
                static_cast<std::uint64_t>(rc),
                "rx_transport failed");
            return;
        }
        ++report_.transactions_compared;
        refreshAndVerifyCounters(line_no, nullptr);
    }

    void executeRxControl(std::uint64_t line_no, const ParsedRecord& rec) {
        if (!checkStimulusTimestamp(line_no, rec.timestamp_ps)) {
            return;
        }
        std::string kind;
        std::string status;
        if (!getRequiredStr(rec, "kind", &kind)
            || !getRequiredStr(rec, "status", &status)
            || (status != "ok" && status != "unsupported")) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "rx_control",
                0,
                1,
                "invalid rx_control attributes");
            return;
        }
        rnic_dpi_packet pkt{};
        std::uint64_t duration_ps = 0;
        if (kind == "cnp") {
            pkt.kind = RNIC_CM_PACKET_CNP;
            std::uint64_t qpn = 0;
            if (status == "ok") {
                if (rec.kv.size() != 3 || !getRequiredU64(rec, "qpn", &qpn)) {
                    fail(
                        RNIC_CM_ERROR_ARGUMENT,
                        RNIC_DPI_DIFF_PARSE,
                        line_no,
                        "rx_control",
                        0,
                        1,
                        "invalid rx_control cnp attributes");
                    return;
                }
                pkt.qpn = static_cast<std::uint32_t>(qpn);
            } else if (rec.kv.size() != 2) {
                fail(
                    RNIC_CM_ERROR_ARGUMENT,
                    RNIC_DPI_DIFF_PARSE,
                    line_no,
                    "rx_control",
                    0,
                    1,
                    "invalid unsupported rx_control cnp attributes");
                return;
            }
        } else if (kind == "pfc") {
            pkt.kind = RNIC_CM_PACKET_PFC;
            if (status == "ok") {
                if (rec.kv.size() != 3
                    || !getRequiredU64(rec, "duration_ps", &duration_ps)) {
                    fail(
                        RNIC_CM_ERROR_ARGUMENT,
                        RNIC_DPI_DIFF_PARSE,
                        line_no,
                        "rx_control",
                        0,
                        1,
                        "invalid rx_control pfc attributes");
                    return;
                }
                pkt.payload_bytes = duration_ps;
            } else if (rec.kv.size() != 2) {
                fail(
                    RNIC_CM_ERROR_ARGUMENT,
                    RNIC_DPI_DIFF_PARSE,
                    line_no,
                    "rx_control",
                    0,
                    1,
                    "invalid unsupported rx_control pfc attributes");
                return;
            }
        } else {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "kind",
                0,
                1,
                "unknown rx_control kind");
            return;
        }

        const std::uint64_t prev_cnp_handled =
            last_nic_counters_.rp_cnp_handled;
        const std::uint64_t prev_pause = last_nic_counters_.rx_pause_ctrl_phy;
        rnic_dpi_rx_result res{};
        const int32_t rc =
            rnic_dpi_rx_packet(endpoint_, &pkt, rec.timestamp_ps, &res);
        const int32_t expected_rc =
            status == "ok" ? RNIC_CM_OK : RNIC_CM_ERROR_UNSUPPORTED;
        if (rc != expected_rc) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_STATUS,
                line_no,
                "status",
                static_cast<std::uint64_t>(expected_rc),
                static_cast<std::uint64_t>(rc),
                "rx_control status diverged");
            return;
        }
        ++report_.transactions_compared;
        refreshAndVerifyCounters(
            line_no,
            [kind, status, duration_ps, prev_cnp_handled, prev_pause](
                const rnic_dpi_counter_set&,
                const rnic_dpi_nic_counter_set& nic,
                const char** field,
                std::uint64_t* exp_v,
                std::uint64_t* act_v) {
                if (status == "ok" && kind == "cnp"
                    && nic.rp_cnp_handled != prev_cnp_handled + 1) {
                    *field = "rp_cnp_handled";
                    *exp_v = prev_cnp_handled + 1;
                    *act_v = nic.rp_cnp_handled;
                    return false;
                }
                if (status == "ok" && kind == "pfc" && duration_ps > 0
                    && nic.rx_pause_ctrl_phy != prev_pause + 1) {
                    *field = "rx_pause_ctrl_phy";
                    *exp_v = prev_pause + 1;
                    *act_v = nic.rx_pause_ctrl_phy;
                    return false;
                }
                return true;
            });
    }

    void executeEvent(std::uint64_t line_no, const ParsedRecord& rec) {
        if (!checkStimulusTimestamp(line_no, rec.timestamp_ps)) {
            return;
        }
        std::string kind_str;
        std::string status;
        if (!getRequiredStr(rec, "kind", &kind_str)
            || !getRequiredStr(rec, "status", &status)
            || (status != "ok" && status != "unsupported")) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "event",
                0,
                1,
                "invalid event attributes");
            return;
        }

        rnic_dpi_event_info ev{};
        std::uint64_t exp_wqe = 0;
        bool check_token_wqe = false;
        std::uint64_t rate_bps = 0;
        if (kind_str == "cnp") {
            if (rec.kv.size() != 2) {
                fail(
                    RNIC_CM_ERROR_ARGUMENT,
                    RNIC_DPI_DIFF_PARSE,
                    line_no,
                    "event",
                    2,
                    rec.kv.size(),
                    "invalid cnp event attributes");
                return;
            }
            ev.kind = RNIC_CM_EVENT_CNP_RECEIVED;
        } else if (kind_str == "rate_updated") {
            ev.kind = RNIC_CM_EVENT_RATE_UPDATED;
            if (status == "ok") {
                if (rec.kv.size() != 3
                    || !getRequiredU64(rec, "rate_bps", &rate_bps)) {
                    fail(
                        RNIC_CM_ERROR_ARGUMENT,
                        RNIC_DPI_DIFF_PARSE,
                        line_no,
                        "rate_bps",
                        0,
                        1,
                        "invalid rate_updated event attributes");
                    return;
                }
                ev.token = rate_bps;
            } else {
                ev.token = 1000000000ULL;
            }
        } else if (kind_str == "pfc_paused") {
            ev.kind = RNIC_CM_EVENT_PFC_PAUSED;
            if (status == "ok") {
                std::uint64_t dur = 0;
                if (rec.kv.size() != 3
                    || !getRequiredU64(rec, "duration_ps", &dur)) {
                    fail(
                        RNIC_CM_ERROR_ARGUMENT,
                        RNIC_DPI_DIFF_PARSE,
                        line_no,
                        "duration_ps",
                        0,
                        1,
                        "invalid pfc_paused event attributes");
                    return;
                }
                ev.token = dur;
            }
        } else if (kind_str == "pfc_resumed") {
            if (rec.kv.size() != 2) {
                fail(
                    RNIC_CM_ERROR_ARGUMENT,
                    RNIC_DPI_DIFF_PARSE,
                    line_no,
                    "event",
                    2,
                    rec.kv.size(),
                    "invalid pfc_resumed event attributes");
                return;
            }
            ev.kind = RNIC_CM_EVENT_PFC_RESUMED;
        } else {
            std::uint64_t numeric_kind = 0;
            std::uint64_t token = 0;
            if (!parseU64Strict(kind_str, &numeric_kind)
                || !getRequiredU64(rec, "token", &token)) {
                fail(
                    RNIC_CM_ERROR_ARGUMENT,
                    RNIC_DPI_DIFF_PARSE,
                    line_no,
                    "kind",
                    0,
                    1,
                    "invalid numeric event attributes");
                return;
            }
            ev.kind = static_cast<std::uint32_t>(numeric_kind);
            ev.token = token;
            if (status == "ok") {
                if (!getRequiredU64(rec, "wqe", &exp_wqe)) {
                    fail(
                        RNIC_CM_ERROR_ARGUMENT,
                        RNIC_DPI_DIFF_PARSE,
                        line_no,
                        "wqe",
                        0,
                        1,
                        "missing wqe attribute on event");
                    return;
                }
                check_token_wqe = true;
                if (ev.kind == RNIC_CM_EVENT_EXTENT_DROPPED
                    || ev.kind == RNIC_CM_EVENT_PACKET_DROPPED) {
                    std::uint64_t loc = RNIC_CM_DROP_LOCATION_FABRIC;
                    std::uint64_t rsn = RNIC_CM_DROP_REASON_QUEUE_OVERFLOW;
                    if (rec.kv.find("drop_location") != rec.kv.end()
                        && !getRequiredU64(rec, "drop_location", &loc)) {
                        fail(
                            RNIC_CM_ERROR_ARGUMENT,
                            RNIC_DPI_DIFF_PARSE,
                            line_no,
                            "drop_location",
                            0,
                            1,
                            "invalid drop_location");
                        return;
                    }
                    if (rec.kv.find("drop_reason") != rec.kv.end()
                        && !getRequiredU64(rec, "drop_reason", &rsn)) {
                        fail(
                            RNIC_CM_ERROR_ARGUMENT,
                            RNIC_DPI_DIFF_PARSE,
                            line_no,
                            "drop_reason",
                            0,
                            1,
                            "invalid drop_reason");
                        return;
                    }
                    ev.drop_location = static_cast<std::uint32_t>(loc);
                    ev.drop_reason = static_cast<std::uint32_t>(rsn);
                }
            }
        }

        if (check_token_wqe) {
            const auto it = token_to_wqe_.find(ev.token);
            if (it == token_to_wqe_.end()) {
                fail(
                    RNIC_CM_ERROR_STATE,
                    RNIC_DPI_DIFF_MISSING_TRANSITION,
                    line_no,
                    "token",
                    ev.token,
                    0,
                    "wire event references a packet token whose packet transition is missing");
                return;
            }
            if (it->second != exp_wqe) {
                fail(
                    RNIC_CM_ERROR_STATE,
                    RNIC_DPI_DIFF_FIELD,
                    line_no,
                    "wqe",
                    exp_wqe,
                    it->second,
                    "event wqe does not match emitted token wqe_id");
                return;
            }
        }

        const std::uint64_t prev_cnp = last_nic_counters_.rp_cnp_handled;
        const std::uint64_t prev_pause = last_nic_counters_.rx_pause_ctrl_phy;
        const int32_t rc = rnic_dpi_event(endpoint_, &ev, rec.timestamp_ps);
        const int32_t expected_rc =
            status == "ok" ? RNIC_CM_OK : RNIC_CM_ERROR_UNSUPPORTED;
        if (rc != expected_rc) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_STATUS,
                line_no,
                "status",
                static_cast<std::uint64_t>(expected_rc),
                static_cast<std::uint64_t>(rc),
                "event status diverged");
            return;
        }
        ++report_.transactions_compared;
        refreshAndVerifyCounters(
            line_no,
            [ev, status, rate_bps, prev_cnp, prev_pause](
                const rnic_dpi_counter_set&,
                const rnic_dpi_nic_counter_set& nic,
                const char** field,
                std::uint64_t* exp_v,
                std::uint64_t* act_v) {
                if (status == "ok" && ev.kind == RNIC_CM_EVENT_CNP_RECEIVED
                    && nic.rp_cnp_handled != prev_cnp + 1) {
                    *field = "rp_cnp_handled";
                    *exp_v = prev_cnp + 1;
                    *act_v = nic.rp_cnp_handled;
                    return false;
                }
                if (status == "ok" && ev.kind == RNIC_CM_EVENT_PFC_PAUSED
                    && nic.rx_pause_ctrl_phy != prev_pause + 1) {
                    *field = "rx_pause_ctrl_phy";
                    *exp_v = prev_pause + 1;
                    *act_v = nic.rx_pause_ctrl_phy;
                    return false;
                }
                if (status == "ok" && ev.kind == RNIC_CM_EVENT_RATE_UPDATED
                    && nic.rp_current_rate_bps != rate_bps) {
                    *field = "rp_current_rate_bps";
                    *exp_v = rate_bps;
                    *act_v = nic.rp_current_rate_bps;
                    return false;
                }
                return true;
            });
    }

    void executeProgress(std::uint64_t line_no, const ParsedRecord& rec) {
        if (!checkStimulusTimestamp(line_no, rec.timestamp_ps)) {
            return;
        }
        std::uint64_t exp_changes = 0;
        if (rec.kv.size() != 1
            || !getRequiredU64(rec, "changes", &exp_changes)) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "progress",
                0,
                1,
                "invalid progress attributes");
            return;
        }
        std::uint64_t act_changes = 0;
        const int32_t rc =
            rnic_dpi_progress(endpoint_, rec.timestamp_ps, &act_changes);
        if (rc != RNIC_CM_OK) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_STATUS,
                line_no,
                "progress",
                RNIC_CM_OK,
                static_cast<std::uint64_t>(rc),
                "progress call failed");
            return;
        }
        if (act_changes != exp_changes) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "changes",
                exp_changes,
                act_changes,
                "progress changes count diverged");
            return;
        }
        ++report_.transactions_compared;
        refreshAndVerifyCounters(line_no, nullptr);
    }

    void executePacket(std::uint64_t line_no, const ParsedRecord& rec) {
        std::uint64_t exp_token = 0;
        std::uint64_t exp_wqe = 0;
        std::uint64_t exp_psn = 0;
        std::uint64_t exp_index = 0;
        std::uint64_t exp_count = 0;
        std::uint64_t exp_offset = 0;
        std::uint64_t exp_bytes = 0;
        std::uint64_t exp_wire = 0;
        if (rec.kv.size() != 8
            || !getRequiredU64(rec, "token", &exp_token)
            || !getRequiredU64(rec, "wqe", &exp_wqe)
            || !getRequiredU64(rec, "psn", &exp_psn)
            || !getRequiredU64(rec, "index", &exp_index)
            || !getRequiredU64(rec, "count", &exp_count)
            || !getRequiredU64(rec, "offset", &exp_offset)
            || !getRequiredU64(rec, "bytes", &exp_bytes)
            || !getRequiredU64(rec, "wire", &exp_wire)) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "packet",
                0,
                1,
                "invalid packet record attributes");
            return;
        }
        uint32_t has_pkt = 0;
        rnic_dpi_packet pkt{};
        const int32_t rc = rnic_dpi_tx_pop_one(endpoint_, &has_pkt, &pkt);
        if (rc != RNIC_CM_OK || has_pkt == 0) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_MISSING_TRANSITION,
                line_no,
                "packet",
                exp_token,
                0,
                "expected emitted packet transition was not produced");
            return;
        }
        if (pkt.issued_at_ps != rec.timestamp_ps) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_TIMESTAMP,
                line_no,
                "issued_at_ps",
                rec.timestamp_ps,
                pkt.issued_at_ps,
                "emitted packet issued_at_ps timestamp diverged");
            return;
        }
        if (pkt.token != exp_token) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "token",
                exp_token,
                pkt.token,
                "packet token diverged");
            return;
        }
        if (pkt.wqe_id != exp_wqe) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "wqe",
                exp_wqe,
                pkt.wqe_id,
                "packet wqe_id diverged");
            return;
        }
        if (pkt.psn != exp_psn) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "psn",
                exp_psn,
                pkt.psn,
                "packet psn diverged");
            return;
        }
        if (pkt.packet_index != exp_index) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "index",
                exp_index,
                pkt.packet_index,
                "packet index diverged");
            return;
        }
        if (pkt.packet_count != exp_count) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "count",
                exp_count,
                pkt.packet_count,
                "packet count diverged");
            return;
        }
        if (pkt.payload_offset_bytes != exp_offset) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "offset",
                exp_offset,
                pkt.payload_offset_bytes,
                "packet payload offset diverged");
            return;
        }
        if (pkt.payload_bytes != exp_bytes) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "bytes",
                exp_bytes,
                pkt.payload_bytes,
                "packet payload bytes diverged");
            return;
        }
        if (pkt.wire_bytes != exp_wire) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "wire",
                exp_wire,
                pkt.wire_bytes,
                "packet wire bytes diverged");
            return;
        }
        token_to_wqe_[pkt.token] = pkt.wqe_id;
        ++report_.transactions_compared;
        refreshAndVerifyCounters(line_no, nullptr);
    }

    void executeCqe(std::uint64_t line_no, const ParsedRecord& rec) {
        if (!checkStimulusTimestamp(line_no, rec.timestamp_ps)) {
            return;
        }
        if (pending_cqe_run_ > 0 && rec.timestamp_ps != pending_cqe_ts_) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_TIMESTAMP,
                line_no,
                "timestamp_ps",
                pending_cqe_ts_,
                rec.timestamp_ps,
                "cqe timestamps within one poll batch must match");
            return;
        }
        std::uint64_t exp_seq = 0;
        std::uint64_t exp_wr_id = 0;
        std::uint64_t exp_wqe = 0;
        std::uint64_t exp_status = 0;
        std::uint64_t exp_bytes = 0;
        std::uint64_t exp_visible = 0;
        if (rec.kv.size() != 6
            || !getRequiredU64(rec, "seq", &exp_seq)
            || !getRequiredU64(rec, "wr_id", &exp_wr_id)
            || !getRequiredU64(rec, "wqe", &exp_wqe)
            || !getRequiredU64(rec, "status", &exp_status)
            || !getRequiredU64(rec, "bytes", &exp_bytes)
            || !getRequiredU64(rec, "visible_at_ps", &exp_visible)) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "cqe",
                0,
                1,
                "invalid cqe record attributes");
            return;
        }

        const std::uint64_t prev_polled = last_counters_.cqes_polled;
        uint32_t has_cqe = 0;
        rnic_dpi_cqe cqe{};
        const int32_t rc =
            rnic_dpi_poll_one(endpoint_, rec.timestamp_ps, &has_cqe, &cqe);
        if (rc != RNIC_CM_OK || has_cqe == 0) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_MISSING_TRANSITION,
                line_no,
                "cqe",
                exp_seq,
                0,
                "expected cqe completion was not visible at poll time");
            return;
        }
        if (cqe.visible_at_ps != exp_visible) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_TIMESTAMP,
                line_no,
                "visible_at_ps",
                exp_visible,
                cqe.visible_at_ps,
                "cqe visible_at_ps timestamp diverged");
            return;
        }
        if (cqe.polled_at_ps != rec.timestamp_ps) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_TIMESTAMP,
                line_no,
                "polled_at_ps",
                rec.timestamp_ps,
                cqe.polled_at_ps,
                "cqe polled_at_ps timestamp diverged");
            return;
        }
        if (cqe.cqe_sequence != exp_seq) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "seq",
                exp_seq,
                cqe.cqe_sequence,
                "cqe sequence diverged");
            return;
        }
        if (cqe.wr_id != exp_wr_id) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "wr_id",
                exp_wr_id,
                cqe.wr_id,
                "cqe wr_id diverged");
            return;
        }
        if (cqe.wqe_id != exp_wqe) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "wqe",
                exp_wqe,
                cqe.wqe_id,
                "cqe wqe_id diverged");
            return;
        }
        if (cqe.status != exp_status) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "status",
                exp_status,
                cqe.status,
                "cqe status diverged");
            return;
        }
        if (cqe.byte_count != exp_bytes) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_FIELD,
                line_no,
                "bytes",
                exp_bytes,
                cqe.byte_count,
                "cqe byte_count diverged");
            return;
        }
        pending_cqe_ts_ = rec.timestamp_ps;
        ++pending_cqe_run_;
        ++report_.transactions_compared;
        refreshAndVerifyCounters(
            line_no,
            [prev_polled](
                const rnic_dpi_counter_set& dev,
                const rnic_dpi_nic_counter_set&,
                const char** field,
                std::uint64_t* exp_v,
                std::uint64_t* act_v) {
                if (dev.cqes_polled != prev_polled + 1) {
                    *field = "cqes_polled";
                    *exp_v = prev_polled + 1;
                    *act_v = dev.cqes_polled;
                    return false;
                }
                return true;
            });
    }

    void executePoll(std::uint64_t line_no, const ParsedRecord& rec) {
        if (!checkStimulusTimestamp(line_no, rec.timestamp_ps)) {
            return;
        }
        std::uint64_t exp_count = 0;
        if (rec.kv.size() != 1 || !getRequiredU64(rec, "count", &exp_count)) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "poll",
                0,
                1,
                "invalid poll attributes");
            return;
        }
        if (pending_cqe_run_ > 0 && rec.timestamp_ps != pending_cqe_ts_) {
            fail(
                RNIC_CM_ERROR_STATE,
                RNIC_DPI_DIFF_TIMESTAMP,
                line_no,
                "timestamp_ps",
                pending_cqe_ts_,
                rec.timestamp_ps,
                "poll timestamp diverged from preceding cqe timestamp");
            return;
        }
        if (exp_count == 0) {
            if (pending_cqe_run_ != 0) {
                fail(
                    RNIC_CM_ERROR_STATE,
                    RNIC_DPI_DIFF_FIELD,
                    line_no,
                    "count",
                    0,
                    pending_cqe_run_,
                    "poll count=0 preceded by cqe records");
                return;
            }
            uint32_t has_cqe = 0;
            rnic_dpi_cqe unexpected_cqe{};
            const int32_t rc = rnic_dpi_poll_one(
                endpoint_, rec.timestamp_ps, &has_cqe, &unexpected_cqe);
            if (rc != RNIC_CM_OK) {
                fail(
                    RNIC_CM_ERROR_STATE,
                    RNIC_DPI_DIFF_STATUS,
                    line_no,
                    "poll",
                    RNIC_CM_OK,
                    static_cast<std::uint64_t>(rc),
                    "poll failed");
                return;
            }
            if (has_cqe != 0) {
                fail(
                    RNIC_CM_ERROR_STATE,
                    RNIC_DPI_DIFF_UNEXPECTED_TRANSITION,
                    line_no,
                    "count",
                    0,
                    1,
                    "golden model produced a visible CQE where trace recorded poll count=0");
                return;
            }
        } else {
            if (pending_cqe_run_ != exp_count) {
                fail(
                    RNIC_CM_ERROR_STATE,
                    pending_cqe_run_ < exp_count
                        ? RNIC_DPI_DIFF_MISSING_TRANSITION
                        : RNIC_DPI_DIFF_FIELD,
                    line_no,
                    "count",
                    exp_count,
                    pending_cqe_run_,
                    "poll count does not match preceding cqe record count");
                return;
            }
            pending_cqe_run_ = 0;
        }
        ++report_.transactions_compared;
        refreshAndVerifyCounters(line_no, nullptr);
    }

    void executeCounterCheck(std::uint64_t line_no, const ParsedRecord& rec) {
        if (!checkStimulusTimestamp(line_no, rec.timestamp_ps)) {
            return;
        }
        if (rec.ordered_kv.empty()) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "counter",
                1,
                0,
                "counter check line must name at least one counter");
            return;
        }
        refreshAndVerifyCounters(line_no, nullptr);
        if (failed_) {
            return;
        }
        for (const auto& kv : rec.ordered_kv) {
            std::uint64_t exp_val = 0;
            if (!parseU64Strict(kv.second, &exp_val)) {
                fail(
                    RNIC_CM_ERROR_ARGUMENT,
                    RNIC_DPI_DIFF_PARSE,
                    line_no,
                    kv.first.c_str(),
                    0,
                    1,
                    "counter expected value must be an unsigned integer");
                return;
            }
            std::uint64_t act_val = 0;
            const int32_t rc = rnic_dpi_counter_by_name(
                endpoint_, kv.first.c_str(), &act_val);
            if (rc != RNIC_CM_OK) {
                fail(
                    RNIC_CM_ERROR_ARGUMENT,
                    RNIC_DPI_DIFF_PARSE,
                    line_no,
                    kv.first.c_str(),
                    0,
                    1,
                    std::string("unknown counter name: ") + kv.first);
                return;
            }
            ++report_.counter_checks_performed;
            if (act_val != exp_val) {
                fail(
                    RNIC_CM_ERROR_STATE,
                    RNIC_DPI_DIFF_COUNTER,
                    line_no,
                    kv.first.c_str(),
                    exp_val,
                    act_val,
                    std::string("inline counter assertion diverged on ")
                        + kv.first);
                return;
            }
        }
        ++report_.transactions_compared;
    }

    void executeRecord(
        std::uint64_t line_no,
        const ParsedRecord& rec,
        uint32_t* out_op_kind) {
        if (!ensureNoUnclosedCqeRun(line_no, rec.verb)) {
            return;
        }
        if (rec.verb == "create") {
            *out_op_kind = RNIC_DPI_OP_CREATE;
            executeCreate(line_no, rec);
            return;
        }
        if (rec.verb == "rx_service") {
            *out_op_kind = RNIC_DPI_OP_RX_SERVICE;
            executeRxService(line_no, rec);
            return;
        }
        if (!created_ || endpoint_ == nullptr) {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_HEADER,
                line_no,
                "create",
                1,
                0,
                "trace must begin with create (and optional rx_service) before stimulus records");
            return;
        }
        if (rec.verb == "post") {
            *out_op_kind = RNIC_DPI_OP_POST;
            executePost(line_no, rec);
        } else if (rec.verb == "doorbell") {
            *out_op_kind = RNIC_DPI_OP_DOORBELL;
            executeDoorbell(line_no, rec);
        } else if (rec.verb == "rx_packet") {
            *out_op_kind = RNIC_DPI_OP_RX_PACKET;
            executeRxPacket(line_no, rec);
        } else if (rec.verb == "rx_transport") {
            *out_op_kind = RNIC_DPI_OP_RX_TRANSPORT;
            executeRxTransport(line_no, rec);
        } else if (rec.verb == "rx_control") {
            *out_op_kind = RNIC_DPI_OP_RX_CONTROL;
            executeRxControl(line_no, rec);
        } else if (rec.verb == "event") {
            *out_op_kind = RNIC_DPI_OP_EVENT;
            executeEvent(line_no, rec);
        } else if (rec.verb == "progress") {
            *out_op_kind = RNIC_DPI_OP_PROGRESS;
            executeProgress(line_no, rec);
        } else if (rec.verb == "packet") {
            *out_op_kind = RNIC_DPI_OP_PACKET;
            executePacket(line_no, rec);
        } else if (rec.verb == "cqe") {
            *out_op_kind = RNIC_DPI_OP_CQE;
            executeCqe(line_no, rec);
        } else if (rec.verb == "poll") {
            *out_op_kind = RNIC_DPI_OP_POLL;
            executePoll(line_no, rec);
        } else if (rec.verb == "counter" || rec.verb == "counters") {
            *out_op_kind = RNIC_DPI_OP_COUNTER_CHECK;
            executeCounterCheck(line_no, rec);
        } else {
            fail(
                RNIC_CM_ERROR_ARGUMENT,
                RNIC_DPI_DIFF_PARSE,
                line_no,
                "verb",
                0,
                1,
                std::string("unknown trace verb: ") + rec.verb);
        }
    }

    rnic_dpi_replay_options options_{};
    bool has_options_{false};
    rnic_dpi_profile_params caller_profile_{};
    bool has_caller_profile_{false};
    std::string caller_profile_name_;
    std::string caller_derived_from_;

    std::vector<TraceLine> lines_;
    std::size_t cursor_{0};
    bool created_{false};
    bool awaiting_rx_service_{false};
    bool use_custom_profile_{false};
    std::string pending_profile_name_;
    std::string pending_derived_from_;
    rnic_dpi_profile_params pending_profile_params_{};
    rnic_dpi_config pending_config_{};

    void* endpoint_{nullptr};
    bool failed_{false};
    bool has_counter_baseline_{false};
    std::uint64_t last_stimulus_ps_{0};
    std::uint64_t last_step_timestamp_ps_{0};
    std::uint64_t last_line_number_{0};
    std::uint64_t pending_cqe_run_{0};
    std::uint64_t pending_cqe_ts_{0};
    std::map<std::uint64_t, std::uint64_t> token_to_wqe_;

    rnic_dpi_counter_set last_counters_{};
    rnic_dpi_nic_counter_set last_nic_counters_{};
    rnic_dpi_replay_report report_{};
    std::string diff_field_;
    std::string diff_message_;
};

}  // namespace

extern "C" {

int32_t rnic_dpi_profile_preset(
    const char* name,
    rnic_dpi_profile_params* out_params) {
    if (name == nullptr || out_params == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_profile cm{};
    const int rc = rnic_cm_profile_preset(name, &cm);
    if (rc != RNIC_CM_OK) {
        return static_cast<int32_t>(rc);
    }
    toDpiProfileParams(cm, out_params);
    return RNIC_CM_OK;
}

void* rnic_dpi_create_preset(
    const char* preset_name,
    const rnic_dpi_config* config) {
    if (preset_name == nullptr || config == nullptr) {
        return nullptr;
    }
    rnic_cm_profile cm_prof{};
    if (rnic_cm_profile_preset(preset_name, &cm_prof) != RNIC_CM_OK) {
        return nullptr;
    }
    rnic_cm_config cm_cfg{};
    toCmConfig(*config, &cm_cfg);
    return static_cast<void*>(rnic_cm_create(&cm_prof, &cm_cfg));
}

void* rnic_dpi_create_preset_with_rx_service(
    const char* preset_name,
    const rnic_dpi_config* config,
    const rnic_dpi_rx_service_config* service) {
    if (preset_name == nullptr || config == nullptr || service == nullptr) {
        return nullptr;
    }
    rnic_cm_profile cm_prof{};
    if (rnic_cm_profile_preset(preset_name, &cm_prof) != RNIC_CM_OK) {
        return nullptr;
    }
    rnic_cm_config cm_cfg{};
    toCmConfig(*config, &cm_cfg);
    rnic_cm_rx_service_config cm_svc{};
    toCmRxService(*service, &cm_svc);
    return static_cast<void*>(
        rnic_cm_create_with_rx_service(&cm_prof, &cm_cfg, &cm_svc));
}

void* rnic_dpi_create(
    const char* profile_name,
    const char* derived_from,
    const rnic_dpi_profile_params* profile,
    const rnic_dpi_config* config) {
    if (profile == nullptr || config == nullptr) {
        return nullptr;
    }
    rnic_cm_profile cm_prof{};
    toCmProfile(profile_name, derived_from, *profile, &cm_prof);
    rnic_cm_config cm_cfg{};
    toCmConfig(*config, &cm_cfg);
    return static_cast<void*>(rnic_cm_create(&cm_prof, &cm_cfg));
}

void* rnic_dpi_create_with_rx_service(
    const char* profile_name,
    const char* derived_from,
    const rnic_dpi_profile_params* profile,
    const rnic_dpi_config* config,
    const rnic_dpi_rx_service_config* service) {
    if (profile == nullptr || config == nullptr || service == nullptr) {
        return nullptr;
    }
    rnic_cm_profile cm_prof{};
    toCmProfile(profile_name, derived_from, *profile, &cm_prof);
    rnic_cm_config cm_cfg{};
    toCmConfig(*config, &cm_cfg);
    rnic_cm_rx_service_config cm_svc{};
    toCmRxService(*service, &cm_svc);
    return static_cast<void*>(
        rnic_cm_create_with_rx_service(&cm_prof, &cm_cfg, &cm_svc));
}

void* rnic_dpi_create_preset_with_host_memory(
    const char* preset_name,
    const rnic_dpi_config* config,
    const rnic_dpi_host_memory_config* host_memory) {
    if (preset_name == nullptr || config == nullptr || host_memory == nullptr) {
        return nullptr;
    }
    rnic_cm_profile cm_prof{};
    if (rnic_cm_profile_preset(preset_name, &cm_prof) != RNIC_CM_OK) {
        return nullptr;
    }
    rnic_cm_config cm_cfg{};
    toCmConfig(*config, &cm_cfg);
    rnic_cm_host_memory_config cm_hm{};
    std::memcpy(&cm_hm, host_memory, sizeof(cm_hm));
    return static_cast<void*>(
        rnic_cm_create_with_host_memory(&cm_prof, &cm_cfg, &cm_hm));
}

void* rnic_dpi_create_with_host_memory(
    const char* profile_name,
    const char* derived_from,
    const rnic_dpi_profile_params* profile,
    const rnic_dpi_config* config,
    const rnic_dpi_host_memory_config* host_memory) {
    if (profile == nullptr || config == nullptr || host_memory == nullptr) {
        return nullptr;
    }
    rnic_cm_profile cm_prof{};
    toCmProfile(profile_name, derived_from, *profile, &cm_prof);
    rnic_cm_config cm_cfg{};
    toCmConfig(*config, &cm_cfg);
    rnic_cm_host_memory_config cm_hm{};
    std::memcpy(&cm_hm, host_memory, sizeof(cm_hm));
    return static_cast<void*>(
        rnic_cm_create_with_host_memory(&cm_prof, &cm_cfg, &cm_hm));
}

void rnic_dpi_destroy(void* handle) {
    rnic_cm_destroy(static_cast<rnic_cm_device*>(handle));
}

int32_t rnic_dpi_set_inflight_limits(
    void* handle,
    uint64_t max_inflight_wqes,
    uint64_t max_inflight_bytes,
    uint64_t max_inflight_packets) {
    if (handle == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    return static_cast<int32_t>(rnic_cm_set_inflight_limits(
        static_cast<rnic_cm_device*>(handle),
        max_inflight_wqes,
        max_inflight_bytes,
        max_inflight_packets));
}

int32_t rnic_dpi_set_rx_refinements(
    void* handle,
    uint8_t flags,
    uint32_t ack_coalesce_max_packets,
    uint64_t ack_hold_ps) {
    if (handle == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    return static_cast<int32_t>(rnic_cm_set_rx_refinements(
        static_cast<rnic_cm_device*>(handle),
        flags,
        ack_coalesce_max_packets,
        ack_hold_ps));
}

int32_t rnic_dpi_post_recv(
    void* handle,
    uint32_t qpn,
    uint64_t count) {
    if (handle == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    return static_cast<int32_t>(rnic_cm_post_recv(
        static_cast<rnic_cm_device*>(handle), qpn, count));
}

int32_t rnic_dpi_rq_available(
    void* handle,
    uint32_t qpn,
    uint64_t* out_available) {
    if (handle == nullptr || out_available == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    return static_cast<int32_t>(rnic_cm_rq_available(
        static_cast<rnic_cm_device*>(handle), qpn, out_available));
}

int32_t rnic_dpi_post(
    void* handle,
    const rnic_dpi_wqe* wqe,
    uint64_t now_ps,
    uint64_t* out_wqe_id) {
    if (handle == nullptr || wqe == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_wqe cm_wqe{};
    cm_wqe.wr_id = wqe->wr_id;
    cm_wqe.flow_id = wqe->flow_id;
    cm_wqe.payload_bytes = wqe->payload_bytes;
    cm_wqe.flow_tag = wqe->flow_tag;
    cm_wqe.destination = wqe->destination;
    cm_wqe.sge_count = wqe->sge_count;
    cm_wqe.traffic_class = wqe->traffic_class;
    cm_wqe.opcode = wqe->opcode;
    cm_wqe.signaled = wqe->signaled;
    return static_cast<int32_t>(rnic_cm_post(
        static_cast<rnic_cm_device*>(handle), &cm_wqe, now_ps, out_wqe_id));
}

int32_t rnic_dpi_post_data_region(
    void* handle,
    const rnic_dpi_wqe* wqe,
    uint64_t allocation_id,
    uint32_t mkey,
    uint64_t allocation_offset_bytes,
    uint64_t now_ps,
    uint64_t* out_wqe_id) {
    if (handle == nullptr || wqe == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_wqe cm_wqe{};
    cm_wqe.wr_id = wqe->wr_id;
    cm_wqe.flow_id = wqe->flow_id;
    cm_wqe.payload_bytes = wqe->payload_bytes;
    cm_wqe.flow_tag = wqe->flow_tag;
    cm_wqe.destination = wqe->destination;
    cm_wqe.sge_count = wqe->sge_count;
    cm_wqe.traffic_class = wqe->traffic_class;
    cm_wqe.opcode = wqe->opcode;
    cm_wqe.signaled = wqe->signaled;
    return static_cast<int32_t>(rnic_cm_post_data_region(
        static_cast<rnic_cm_device*>(handle),
        &cm_wqe,
        allocation_id,
        mkey,
        allocation_offset_bytes,
        now_ps,
        out_wqe_id));
}

int32_t rnic_dpi_doorbell(
    void* handle,
    uint64_t now_ps,
    rnic_dpi_doorbell_batch* out_batch) {
    if (handle == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_doorbell_batch cm_batch{};
    const int rc = rnic_cm_doorbell(
        static_cast<rnic_cm_device*>(handle),
        now_ps,
        out_batch != nullptr ? &cm_batch : nullptr);
    if (out_batch != nullptr) {
        std::memcpy(out_batch, &cm_batch, sizeof(*out_batch));
    }
    return static_cast<int32_t>(rc);
}

int32_t rnic_dpi_rx_packet(
    void* handle,
    const rnic_dpi_packet* packet,
    uint64_t now_ps,
    rnic_dpi_rx_result* out_result) {
    if (handle == nullptr || packet == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_packet cm_pkt{};
    std::memcpy(&cm_pkt, packet, sizeof(cm_pkt));
    rnic_cm_rx_result cm_res{};
    const int rc = rnic_cm_rx_packet(
        static_cast<rnic_cm_device*>(handle),
        &cm_pkt,
        now_ps,
        out_result != nullptr ? &cm_res : nullptr);
    if (out_result != nullptr) {
        std::memcpy(out_result, &cm_res, sizeof(*out_result));
    }
    return static_cast<int32_t>(rc);
}

int32_t rnic_dpi_rx_packet_opcode(
    void* handle,
    const rnic_dpi_packet* packet,
    uint8_t opcode,
    uint64_t now_ps,
    rnic_dpi_rx_result* out_result) {
    if (handle == nullptr || packet == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_packet cm_pkt{};
    std::memcpy(&cm_pkt, packet, sizeof(cm_pkt));
    rnic_cm_rx_result cm_res{};
    const int rc = rnic_cm_rx_packet_opcode(
        static_cast<rnic_cm_device*>(handle),
        &cm_pkt,
        opcode,
        now_ps,
        out_result != nullptr ? &cm_res : nullptr);
    if (out_result != nullptr) {
        std::memcpy(out_result, &cm_res, sizeof(*out_result));
    }
    return static_cast<int32_t>(rc);
}

int32_t rnic_dpi_rx_pop_reply(
    void* handle,
    uint32_t* out_has_reply,
    rnic_dpi_rx_result* out_reply) {
    if (handle == nullptr || out_has_reply == nullptr || out_reply == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_rx_result cm_res{};
    const int rc = rnic_cm_rx_pop_reply(
        static_cast<rnic_cm_device*>(handle), out_has_reply, &cm_res);
    if (rc == RNIC_CM_OK) {
        std::memcpy(out_reply, &cm_res, sizeof(*out_reply));
    }
    return static_cast<int32_t>(rc);
}

int32_t rnic_dpi_event(
    void* handle,
    const rnic_dpi_event_info* event,
    uint64_t now_ps) {
    if (handle == nullptr || event == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_event_info cm_ev{};
    std::memcpy(&cm_ev, event, sizeof(cm_ev));
    return static_cast<int32_t>(rnic_cm_event(
        static_cast<rnic_cm_device*>(handle), &cm_ev, now_ps));
}

int32_t rnic_dpi_progress(
    void* handle,
    uint64_t now_ps,
    uint64_t* out_changes) {
    if (handle == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    return static_cast<int32_t>(rnic_cm_progress(
        static_cast<rnic_cm_device*>(handle), now_ps, out_changes));
}

int32_t rnic_dpi_next_event_ps(
    void* handle,
    uint64_t* out_now_ps) {
    if (handle == nullptr || out_now_ps == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    return static_cast<int32_t>(rnic_cm_next_event_ps(
        static_cast<rnic_cm_device*>(handle), out_now_ps));
}

int32_t rnic_dpi_poll_one(
    void* handle,
    uint64_t now_ps,
    uint32_t* out_has_cqe,
    rnic_dpi_cqe* out_cqe) {
    if (handle == nullptr || out_has_cqe == nullptr || out_cqe == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    *out_has_cqe = 0;
    std::memset(out_cqe, 0, sizeof(*out_cqe));
    rnic_cm_cqe cm_cqe{};
    std::size_t count = 0;
    const int rc = rnic_cm_poll(
        static_cast<rnic_cm_device*>(handle), &cm_cqe, 1u, now_ps, &count);
    if (rc != RNIC_CM_OK) {
        return static_cast<int32_t>(rc);
    }
    if (count == 1u) {
        *out_has_cqe = 1u;
        std::memcpy(out_cqe, &cm_cqe, sizeof(*out_cqe));
    }
    return RNIC_CM_OK;
}

int32_t rnic_dpi_tx_pop_one(
    void* handle,
    uint32_t* out_has_packet,
    rnic_dpi_packet* out_packet) {
    if (handle == nullptr || out_has_packet == nullptr
        || out_packet == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    *out_has_packet = 0;
    std::memset(out_packet, 0, sizeof(*out_packet));
    rnic_cm_packet cm_pkt{};
    std::size_t count = 0;
    const int rc = rnic_cm_tx_next(
        static_cast<rnic_cm_device*>(handle), &cm_pkt, 1u, &count);
    if (rc != RNIC_CM_OK) {
        return static_cast<int32_t>(rc);
    }
    if (count == 1u) {
        *out_has_packet = 1u;
        std::memcpy(out_packet, &cm_pkt, sizeof(*out_packet));
    }
    return RNIC_CM_OK;
}

int32_t rnic_dpi_counters(
    void* handle,
    rnic_dpi_counter_set* out_counters) {
    if (handle == nullptr || out_counters == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_counter_set cm{};
    const int rc =
        rnic_cm_counters(static_cast<rnic_cm_device*>(handle), &cm);
    if (rc == RNIC_CM_OK) {
        std::memcpy(out_counters, &cm, sizeof(*out_counters));
    }
    return static_cast<int32_t>(rc);
}

int32_t rnic_dpi_nic_counters(
    void* handle,
    rnic_dpi_nic_counter_set* out_counters) {
    if (handle == nullptr || out_counters == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_nic_counter_set cm{};
    const int rc =
        rnic_cm_nic_counters(static_cast<rnic_cm_device*>(handle), &cm);
    if (rc == RNIC_CM_OK) {
        std::memcpy(out_counters, &cm, sizeof(*out_counters));
    }
    return static_cast<int32_t>(rc);
}

uint32_t rnic_dpi_counter_count(void) {
    return SIMLLM_RNIC_DPI_TOTAL_COUNTER_COUNT;
}

const char* rnic_dpi_counter_name_at(uint32_t index) {
    if (index >= SIMLLM_RNIC_DPI_TOTAL_COUNTER_COUNT) {
        return "";
    }
    return kCounterTable[index].name;
}

int32_t rnic_dpi_counter_by_name(
    void* handle,
    const char* name,
    uint64_t* out_value) {
    if (handle == nullptr || name == nullptr || out_value == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    for (std::uint32_t i = 0; i < SIMLLM_RNIC_DPI_TOTAL_COUNTER_COUNT; ++i) {
        if (std::strcmp(kCounterTable[i].name, name) == 0) {
            rnic_dpi_counter_set dev{};
            rnic_dpi_nic_counter_set nic{};
            if (kCounterTable[i].is_nic) {
                const int32_t rc = rnic_dpi_nic_counters(handle, &nic);
                if (rc != RNIC_CM_OK) {
                    return rc;
                }
            } else {
                const int32_t rc = rnic_dpi_counters(handle, &dev);
                if (rc != RNIC_CM_OK) {
                    return rc;
                }
            }
            *out_value = readCounterAt(kCounterTable[i], dev, nic);
            return RNIC_CM_OK;
        }
    }
    return RNIC_CM_ERROR_ARGUMENT;
}

int32_t rnic_dpi_memory_access_count(
    void* handle,
    uint64_t* out_count) {
    if (handle == nullptr || out_count == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    return static_cast<int32_t>(rnic_cm_memory_access_count(
        static_cast<rnic_cm_device*>(handle), out_count));
}

int32_t rnic_dpi_memory_access_at(
    void* handle,
    uint64_t index,
    rnic_dpi_memory_access_record* out_record) {
    if (handle == nullptr || out_record == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_memory_access_record cm_rec{};
    const int rc = rnic_cm_memory_access_at(
        static_cast<rnic_cm_device*>(handle), index, &cm_rec);
    if (rc == RNIC_CM_OK) {
        std::memcpy(out_record, &cm_rec, sizeof(*out_record));
    }
    return static_cast<int32_t>(rc);
}

int32_t rnic_dpi_metadata_accounting(
    void* handle,
    rnic_dpi_metadata_accounting_set* out_accounting) {
    if (handle == nullptr || out_accounting == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    rnic_cm_metadata_accounting_set cm_acc{};
    const int rc = rnic_cm_metadata_accounting(
        static_cast<rnic_cm_device*>(handle), &cm_acc);
    if (rc == RNIC_CM_OK) {
        std::memcpy(out_accounting, &cm_acc, sizeof(*out_accounting));
    }
    return static_cast<int32_t>(rc);
}

int32_t rnic_dpi_write_trace(
    void* handle,
    const char* path) {
    if (handle == nullptr || path == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    return static_cast<int32_t>(
        rnic_cm_trace(static_cast<rnic_cm_device*>(handle), path));
}

void* rnic_dpi_replay_open(
    const char* trace_path,
    const rnic_dpi_replay_options* options,
    const char* caller_profile_name,
    const char* caller_derived_from,
    const rnic_dpi_profile_params* caller_profile) {
    try {
        auto session = std::make_unique<ReplaySession>(
            trace_path,
            options,
            caller_profile_name,
            caller_derived_from,
            caller_profile);
        return static_cast<void*>(session.release());
    } catch (const std::exception&) {
        return nullptr;
    }
}

int32_t rnic_dpi_replay_step(
    void* session,
    rnic_dpi_step_record* out_step,
    rnic_dpi_replay_report* out_report) {
    if (session == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    try {
        return static_cast<ReplaySession*>(session)->step(out_step, out_report);
    } catch (const std::exception&) {
        return RNIC_CM_ERROR_INTERNAL;
    }
}

int32_t rnic_dpi_replay_compare_dut(
    void* session,
    uint64_t dut_timestamp_ps,
    const rnic_dpi_counter_set* dut_counters,
    const rnic_dpi_nic_counter_set* dut_nic_counters,
    rnic_dpi_replay_report* out_report) {
    if (session == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    try {
        return static_cast<ReplaySession*>(session)->compareDut(
            dut_timestamp_ps, dut_counters, dut_nic_counters, out_report);
    } catch (const std::exception&) {
        return RNIC_CM_ERROR_INTERNAL;
    }
}

int32_t rnic_dpi_replay_report_read(
    void* session,
    rnic_dpi_replay_report* out_report) {
    if (session == nullptr || out_report == nullptr) {
        return RNIC_CM_ERROR_ARGUMENT;
    }
    *out_report = static_cast<ReplaySession*>(session)->report();
    return RNIC_CM_OK;
}

const char* rnic_dpi_replay_diff_field(void* session) {
    if (session == nullptr) {
        return "";
    }
    return static_cast<ReplaySession*>(session)->diffField();
}

const char* rnic_dpi_replay_diff_message(void* session) {
    if (session == nullptr) {
        return "";
    }
    return static_cast<ReplaySession*>(session)->diffMessage();
}

void rnic_dpi_replay_close(void* session) {
    delete static_cast<ReplaySession*>(session);
}

int32_t rnic_dpi_replay_trace_file(
    const char* trace_path,
    const rnic_dpi_replay_options* options,
    const char* caller_profile_name,
    const char* caller_derived_from,
    const rnic_dpi_profile_params* caller_profile,
    rnic_dpi_replay_report* out_report,
    rnic_dpi_counter_set* out_counters,
    rnic_dpi_nic_counter_set* out_nic_counters) {
    void* raw = rnic_dpi_replay_open(
        trace_path,
        options,
        caller_profile_name,
        caller_derived_from,
        caller_profile);
    if (raw == nullptr) {
        if (out_report != nullptr) {
            std::memset(out_report, 0, sizeof(*out_report));
            out_report->status = RNIC_CM_ERROR_INTERNAL;
            out_report->diff_kind = RNIC_DPI_DIFF_IO;
            out_report->first_diff_line = 1;
        }
        return RNIC_CM_ERROR_INTERNAL;
    }
    ReplaySession* sess = static_cast<ReplaySession*>(raw);
    rnic_dpi_step_record step_rec{};
    rnic_dpi_replay_report rep{};
    int32_t rc = sess->report().status;
    while (rc == RNIC_CM_OK) {
        rc = sess->step(&step_rec, &rep);
        if (rc != RNIC_CM_OK || step_rec.at_eof != 0) {
            break;
        }
    }
    rep = sess->report();
    if (out_report != nullptr) {
        *out_report = rep;
    }
    if (out_counters != nullptr) {
        *out_counters = sess->counters();
    }
    if (out_nic_counters != nullptr) {
        *out_nic_counters = sess->nicCounters();
    }
    const int32_t final_status = static_cast<int32_t>(rep.status);
    rnic_dpi_replay_close(raw);
    return final_status;
}

}  // extern "C"
