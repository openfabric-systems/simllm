#ifndef SIMLLM_RNIC_RNIC_CMODEL_DPI_H
#define SIMLLM_RNIC_RNIC_CMODEL_DPI_H

/*
 * IEEE 1800-2017 SystemVerilog DPI-C boundary and append-only stimulus trace
 * reader for the native RNIC golden C model.
 *
 * Every handle crosses the boundary as `void*` (SystemVerilog `chandle`),
 * every string crosses as `const char*` (SystemVerilog `string`), every
 * integer uses explicit fixed width (`int32_t`, `uint32_t`, `uint64_t`), and
 * every structure is flat, 8-byte aligned, free of unpacked arrays, and free
 * of implicit compiler padding.
 */

#include <stdint.h>

#include "simllm/rnic/rnic_cmodel_c.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SIMLLM_RNIC_DPI_ABI_VERSION 1u
#define SIMLLM_RNIC_DPI_DEVICE_COUNTER_COUNT 26u
#define SIMLLM_RNIC_DPI_NIC_COUNTER_COUNT 48u
#define SIMLLM_RNIC_DPI_TOTAL_COUNTER_COUNT 74u

enum {
    RNIC_DPI_OP_NONE = 0,
    RNIC_DPI_OP_CREATE = 1,
    RNIC_DPI_OP_RX_SERVICE = 2,
    RNIC_DPI_OP_POST = 3,
    RNIC_DPI_OP_DOORBELL = 4,
    RNIC_DPI_OP_RX_PACKET = 5,
    RNIC_DPI_OP_RX_TRANSPORT = 6,
    RNIC_DPI_OP_RX_CONTROL = 7,
    RNIC_DPI_OP_EVENT = 8,
    RNIC_DPI_OP_PROGRESS = 9,
    RNIC_DPI_OP_PACKET = 10,
    RNIC_DPI_OP_CQE = 11,
    RNIC_DPI_OP_POLL = 12,
    RNIC_DPI_OP_COUNTER_CHECK = 13
};

enum {
    RNIC_DPI_DIFF_NONE = 0,
    RNIC_DPI_DIFF_PARSE = 1,
    RNIC_DPI_DIFF_HEADER = 2,
    RNIC_DPI_DIFF_TIMESTAMP = 3,
    RNIC_DPI_DIFF_FIELD = 4,
    RNIC_DPI_DIFF_MISSING_TRANSITION = 5,
    RNIC_DPI_DIFF_UNEXPECTED_TRANSITION = 6,
    RNIC_DPI_DIFF_COUNTER = 7,
    RNIC_DPI_DIFF_STATUS = 8,
    RNIC_DPI_DIFF_IO = 9
};

/* Numeric profile parameters without char arrays or unpacked byte arrays.
 * Total size: 304 bytes, 8-byte aligned, zero implicit padding. */
typedef struct rnic_dpi_profile_params {
    uint32_t version;
    uint32_t derived_link_factor;

    uint64_t link_bps;
    uint64_t goodput_bps;
    uint64_t mtu_bytes;
    uint64_t wire_header_bytes;

    uint64_t t_eff_ps;
    uint64_t wire_round_trip_floor_ps;
    uint64_t doorbell_service_ps;
    uint64_t wqe_fetch_service_ps;
    uint64_t qpc_lookup_service_ps;
    uint64_t scheduler_service_ps;
    uint64_t cqe_write_service_ps;

    uint64_t sq_depth;
    uint64_t max_inflight_bytes;
    uint64_t max_inflight_packets;

    uint64_t tx_pps_per_qp;
    uint64_t tx_pps_per_nic;
    uint64_t rx_pps_per_qp_rc;
    uint64_t rx_pps_per_qp_ud;
    uint64_t rx_pps_per_nic;

    uint64_t rx_ingress_bytes;
    uint64_t rx_drain_bps;
    uint64_t internal_budget_bps;
    uint64_t rto_ps;
    uint64_t cnp_min_interval_ps;
    uint64_t dcqcn_alpha_update_ps;
    uint64_t dcqcn_rate_reduce_ps;
    uint64_t dcqcn_byte_reset;
    uint64_t dcqcn_rate_step_bps;
    uint64_t selective_repeat_window;

    uint8_t loopback_priority;
    uint8_t recovery;
    uint8_t ack_coalescing;
    uint8_t dcqcn_enabled;
    uint8_t ecn_stamp;
    uint8_t pfc_enabled;
    uint8_t global_pause_tx;
    uint8_t pause_propagates;
    uint8_t firmware_counter_variant;
    uint8_t exact_wire_headers;
    uint8_t reserved1;
    uint8_t reserved2;
    uint32_t reserved3;

    uint64_t np_cnp_threshold_bytes;
    uint64_t dcqcn_alpha_init_ppm;
    uint64_t dcqcn_alpha_gain_ppm;
    uint64_t dcqcn_rate_increase_step_bps;
    uint64_t dcqcn_rate_increase_interval_ps;
    uint64_t dcqcn_rate_floor_bps;
} rnic_dpi_profile_params;

/* Total size: 80 bytes, matching rnic_cm_config without unpacked arrays. */
typedef struct rnic_dpi_config {
    uint32_t version;
    uint32_t qpn;
    uint32_t source;
    uint32_t reserved0;
    uint64_t policy_context_token;
    uint64_t sq_depth;
    uint64_t cq_depth;
    uint8_t packetization;
    uint8_t trace_enabled;
    uint8_t receive;
    uint8_t firmware_counter_variant;
    uint8_t congestion_control;
    uint8_t queue_pairs_per_port;
    uint8_t receive_refinements;
    uint8_t staged_dcqcn;
    uint64_t max_inflight_wqes;
    uint64_t max_inflight_bytes;
    uint64_t mtu_bytes;
    uint64_t max_inflight_packets;
} rnic_dpi_config;

/* Total size: 32 bytes. */
typedef struct rnic_dpi_host_memory_config {
    uint32_t version;
    uint32_t mkey;
    uint64_t data_allocation_id;
    uint64_t page_size_bytes;
    uint64_t page_count;
} rnic_dpi_host_memory_config;

/* Total size: 48 bytes. */
typedef struct rnic_dpi_rx_service_config {
    uint32_t version;
    uint32_t mode;
    uint32_t ready_semantics;
    uint32_t reserved0;
    uint64_t beat_bytes;
    uint64_t period_ps;
    uint64_t phase_ps;
    uint64_t token_capacity_bytes;
} rnic_dpi_rx_service_config;

/* Total size: 48 bytes, explicitly padded at offsets 39..47. */
typedef struct rnic_dpi_wqe {
    uint64_t wr_id;
    uint64_t flow_id;
    uint64_t payload_bytes;
    uint32_t flow_tag;
    uint32_t destination;
    uint32_t sge_count;
    uint8_t traffic_class;
    uint8_t opcode;
    uint8_t signaled;
    uint8_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;
} rnic_dpi_wqe;

/* Total size: 32 bytes. */
typedef struct rnic_dpi_doorbell_batch {
    uint64_t batch_id;
    uint64_t wqe_count;
    uint64_t rung_at_ps;
    uint64_t observed_at_ps;
} rnic_dpi_doorbell_batch;

/* Total size: 80 bytes. */
typedef struct rnic_dpi_packet {
    uint64_t token;
    uint64_t wqe_id;
    uint64_t wr_id;
    uint64_t payload_offset_bytes;
    uint64_t payload_bytes;
    uint64_t wire_bytes;
    uint64_t issued_at_ps;
    uint32_t qpn;
    uint32_t destination;
    uint32_t psn;
    uint32_t packet_index;
    uint32_t packet_count;
    uint8_t kind;
    uint8_t traffic_class;
    uint8_t service;
    uint8_t last_of_message;
} rnic_dpi_packet;

/* Total size: 48 bytes. */
typedef struct rnic_dpi_rx_result {
    uint32_t outcome;
    uint32_t has_reply;
    uint32_t reply_kind;
    uint32_t reply_psn;
    uint64_t reply_wire_bytes;
    uint64_t ingress_occupancy_bytes;
    uint32_t has_cnp;
    uint32_t cnp_source;
    uint32_t cnp_qpn;
    uint32_t reply_msn;
} rnic_dpi_rx_result;

/* Total size: 24 bytes. */
typedef struct rnic_dpi_event_info {
    uint32_t kind;
    uint32_t drop_location;
    uint32_t drop_reason;
    uint32_t ecn_marked;
    uint64_t token;
} rnic_dpi_event_info;

/* Total size: 72 bytes. */
typedef struct rnic_dpi_cqe {
    uint64_t cqe_sequence;
    uint64_t wr_id;
    uint64_t wqe_id;
    uint64_t sq_sequence;
    uint64_t byte_count;
    uint64_t visible_at_ps;
    uint64_t polled_at_ps;
    uint32_t qpn;
    uint32_t status;
    uint32_t opcode;
    uint32_t valid_fields;
} rnic_dpi_cqe;

/* Total size: 216 bytes (26 uint64_t counters). */
typedef struct rnic_dpi_counter_set {
    uint32_t version;
    uint32_t reserved0;
    uint64_t posted_wqes;
    uint64_t sq_full_rejections;
    uint64_t doorbells;
    uint64_t doorbelled_wqes;
    uint64_t network_submit_attempts;
    uint64_t network_accepted;
    uint64_t network_busy;
    uint64_t network_rejected;
    uint64_t network_delivered;
    uint64_t network_dropped;
    uint64_t cqes_visible;
    uint64_t cqes_polled;
    uint64_t cq_overruns;
    uint64_t sq_reclaimed_wqes;
    uint64_t sq_high_watermark;
    uint64_t cq_high_watermark;
    uint64_t tx_packets;
    uint64_t tx_payload_bytes;
    uint64_t tx_wire_bytes;
    uint64_t tx_window_stalls;
    uint64_t tx_pacer_stalls;
    uint64_t tx_inflight_wqes;
    uint64_t tx_inflight_bytes;
    uint64_t tx_packets_dropped;
    uint64_t tx_late_releases;
    uint64_t tx_inflight_packets;
} rnic_dpi_counter_set;

/* Total size: 392 bytes (48 uint64_t counters). */
typedef struct rnic_dpi_nic_counter_set {
    uint32_t version;
    uint32_t reserved0;
    uint64_t packet_seq_err;
    uint64_t roce_adp_retrans;
    uint64_t roce_slow_restart_cnps;
    uint64_t local_ack_timeout_err;
    uint64_t rp_cnp_handled;
    uint64_t rp_cnp_ignored;
    uint64_t out_of_sequence;
    uint64_t duplicate_request;
    uint64_t rx_discards_phy;
    uint64_t rx_prio0_discards;
    uint64_t tx_pause_ctrl_phy;
    uint64_t tx_global_pause;
    uint64_t np_cnp_sent;
    uint64_t rx_write_requests;
    uint64_t rx_packets_phy;
    uint64_t rx_bytes_phy;
    uint64_t tx_packets_phy;
    uint64_t tx_bytes_phy;
    uint64_t np_ecn_marked_roce_packets;
    uint64_t rx_pause_ctrl_phy;
    uint64_t rx_global_pause;
    uint64_t rx_out_of_buffer;
    uint64_t outbound_pci_stalled_rd;
    uint64_t outbound_pci_stalled_wr;
    uint64_t rx_packets_offered;
    uint64_t rx_packets_delivered;
    uint64_t rx_discards_meter;
    uint64_t rx_discards_rate;
    uint64_t rx_discards_sequence;
    uint64_t rx_payload_bytes_delivered;
    uint64_t rx_ingress_occupancy_bytes;
    uint64_t rx_ingress_high_watermark_bytes;
    uint64_t tx_packets_retransmitted;
    uint64_t tx_recovery_episodes;
    uint64_t tx_timeouts;
    uint64_t tx_stale_terminals;
    uint64_t np_congestion_observed;
    uint64_t np_cnps_suppressed;
    uint64_t rp_current_rate_bps;
    uint64_t rp_min_rate_bps;
    uint64_t rp_alpha_ppm;
    uint64_t rp_rate_cuts;
    uint64_t rp_rate_increases;
    uint64_t roce_slow_restart;
    uint64_t roce_slow_restart_trans;
    uint64_t rp_target_rate_bps;
    uint64_t rp_recovery_stage;
    uint64_t rp_alpha_updates;
} rnic_dpi_nic_counter_set;

/* Total size: 96 bytes. */
typedef struct rnic_dpi_memory_access_record {
    uint64_t allocation_id;
    uint32_t mkey;
    uint32_t object_kind;
    uint64_t page_index;
    uint32_t client_id;
    uint32_t stage_count;
    uint64_t client_token;
    uint32_t stage_0;
    uint32_t stage_1;
    uint32_t stage_2;
    uint32_t translation_tx_count;
    uint64_t translation_tx_id_0;
    uint64_t translation_tx_id_1;
    uint64_t access_transaction_id;
    uint64_t submitted_at_ps;
    uint64_t completed_at_ps;
} rnic_dpi_memory_access_record;

/* Total size: 64 bytes. */
typedef struct rnic_dpi_metadata_accounting_set {
    uint32_t version;
    uint32_t reserved0;
    uint64_t mtt_mpt_transactions;
    uint64_t mtt_mpt_useful_bytes;
    uint64_t mtt_mpt_transferred_bytes;
    uint64_t mtt_mpt_device_to_host_tlps;
    uint64_t qpc_icm_transactions;
    uint64_t qpc_icm_useful_bytes;
    uint64_t qpc_icm_transferred_bytes;
} rnic_dpi_metadata_accounting_set;

/* Scenario overrides for trace replay when non-header runtime flags or custom
 * caller profiles were used during recording. Total size: 80 bytes. */
typedef struct rnic_dpi_replay_options {
    uint32_t version;
    uint32_t use_caller_profile;
    uint32_t has_config_overrides;
    uint8_t receive;
    uint8_t firmware_counter_variant;
    uint8_t congestion_control;
    uint8_t queue_pairs_per_port;
    uint64_t source;
    uint64_t policy_context_token;
    uint64_t max_inflight_wqes;
    uint64_t max_inflight_bytes;
    uint64_t mtu_bytes;
    uint64_t default_rx_last_of_message;
    uint64_t max_inflight_packets;
    uint8_t receive_refinements;
    uint8_t staged_dcqcn;
    uint8_t reserved0;
    uint8_t reserved1;
    uint32_t reserved2;
} rnic_dpi_replay_options;

/* Localization report for trace replay and DUT counter checks.
 * Total size: 56 bytes. */
typedef struct rnic_dpi_replay_report {
    uint32_t status;
    uint32_t diff_kind;
    uint64_t lines_replayed;
    uint64_t transactions_compared;
    uint64_t counter_checks_performed;
    uint64_t first_diff_line;
    uint64_t expected_value;
    uint64_t actual_value;
} rnic_dpi_replay_report;

/* Per-transaction state yielded by rnic_dpi_replay_step. Total size: 632 bytes. */
typedef struct rnic_dpi_step_record {
    uint64_t line_number;
    uint64_t timestamp_ps;
    uint32_t op_kind;
    uint32_t at_eof;
    rnic_dpi_counter_set counters;
    rnic_dpi_nic_counter_set nic_counters;
} rnic_dpi_step_record;

/* Preset helper filling numeric profile parameters. */
int32_t rnic_dpi_profile_preset(
    const char* name,
    rnic_dpi_profile_params* out_params);

/* Endpoint lifecycle entry points (`void*` <-> SystemVerilog `chandle`). */
void* rnic_dpi_create_preset(
    const char* preset_name,
    const rnic_dpi_config* config);

void* rnic_dpi_create_preset_with_rx_service(
    const char* preset_name,
    const rnic_dpi_config* config,
    const rnic_dpi_rx_service_config* service);

void* rnic_dpi_create(
    const char* profile_name,
    const char* derived_from,
    const rnic_dpi_profile_params* profile,
    const rnic_dpi_config* config);

void* rnic_dpi_create_with_rx_service(
    const char* profile_name,
    const char* derived_from,
    const rnic_dpi_profile_params* profile,
    const rnic_dpi_config* config,
    const rnic_dpi_rx_service_config* service);

void* rnic_dpi_create_preset_with_host_memory(
    const char* preset_name,
    const rnic_dpi_config* config,
    const rnic_dpi_host_memory_config* host_memory);

void* rnic_dpi_create_with_host_memory(
    const char* profile_name,
    const char* derived_from,
    const rnic_dpi_profile_params* profile,
    const rnic_dpi_config* config,
    const rnic_dpi_host_memory_config* host_memory);

void rnic_dpi_destroy(void* handle);

int32_t rnic_dpi_set_inflight_limits(
    void* handle,
    uint64_t max_inflight_wqes,
    uint64_t max_inflight_bytes,
    uint64_t max_inflight_packets);

int32_t rnic_dpi_set_rx_refinements(
    void* handle,
    uint8_t flags,
    uint32_t ack_coalesce_max_packets,
    uint64_t ack_hold_ps);

int32_t rnic_dpi_post_recv(
    void* handle,
    uint32_t qpn,
    uint64_t count);

int32_t rnic_dpi_rq_available(
    void* handle,
    uint32_t qpn,
    uint64_t* out_available);

/* Stimulus, drain, clock-step, counter, and trace entry points. */
int32_t rnic_dpi_post(
    void* handle,
    const rnic_dpi_wqe* wqe,
    uint64_t now_ps,
    uint64_t* out_wqe_id);

int32_t rnic_dpi_post_data_region(
    void* handle,
    const rnic_dpi_wqe* wqe,
    uint64_t allocation_id,
    uint32_t mkey,
    uint64_t allocation_offset_bytes,
    uint64_t now_ps,
    uint64_t* out_wqe_id);

int32_t rnic_dpi_doorbell(
    void* handle,
    uint64_t now_ps,
    rnic_dpi_doorbell_batch* out_batch);

int32_t rnic_dpi_rx_packet(
    void* handle,
    const rnic_dpi_packet* packet,
    uint64_t now_ps,
    rnic_dpi_rx_result* out_result);

int32_t rnic_dpi_rx_packet_opcode(
    void* handle,
    const rnic_dpi_packet* packet,
    uint8_t opcode,
    uint64_t now_ps,
    rnic_dpi_rx_result* out_result);

int32_t rnic_dpi_rx_pop_reply(
    void* handle,
    uint32_t* out_has_reply,
    rnic_dpi_rx_result* out_reply);

int32_t rnic_dpi_event(
    void* handle,
    const rnic_dpi_event_info* event,
    uint64_t now_ps);

int32_t rnic_dpi_progress(
    void* handle,
    uint64_t now_ps,
    uint64_t* out_changes);

int32_t rnic_dpi_next_event_ps(
    void* handle,
    uint64_t* out_now_ps);

int32_t rnic_dpi_poll_one(
    void* handle,
    uint64_t now_ps,
    uint32_t* out_has_cqe,
    rnic_dpi_cqe* out_cqe);

int32_t rnic_dpi_tx_pop_one(
    void* handle,
    uint32_t* out_has_packet,
    rnic_dpi_packet* out_packet);

int32_t rnic_dpi_counters(
    void* handle,
    rnic_dpi_counter_set* out_counters);

int32_t rnic_dpi_nic_counters(
    void* handle,
    rnic_dpi_nic_counter_set* out_counters);

uint32_t rnic_dpi_counter_count(void);

const char* rnic_dpi_counter_name_at(uint32_t index);

int32_t rnic_dpi_counter_by_name(
    void* handle,
    const char* name,
    uint64_t* out_value);

int32_t rnic_dpi_memory_access_count(
    void* handle,
    uint64_t* out_count);

int32_t rnic_dpi_memory_access_at(
    void* handle,
    uint64_t index,
    rnic_dpi_memory_access_record* out_record);

int32_t rnic_dpi_metadata_accounting(
    void* handle,
    rnic_dpi_metadata_accounting_set* out_accounting);

int32_t rnic_dpi_write_trace(
    void* handle,
    const char* path);

/* Interactive transaction-by-transaction replay session for UVM scoreboards
 * and C verification harnesses. */
void* rnic_dpi_replay_open(
    const char* trace_path,
    const rnic_dpi_replay_options* options,
    const char* caller_profile_name,
    const char* caller_derived_from,
    const rnic_dpi_profile_params* caller_profile);

int32_t rnic_dpi_replay_step(
    void* session,
    rnic_dpi_step_record* out_step,
    rnic_dpi_replay_report* out_report);

int32_t rnic_dpi_replay_compare_dut(
    void* session,
    uint64_t dut_timestamp_ps,
    const rnic_dpi_counter_set* dut_counters,
    const rnic_dpi_nic_counter_set* dut_nic_counters,
    rnic_dpi_replay_report* out_report);

int32_t rnic_dpi_replay_report_read(
    void* session,
    rnic_dpi_replay_report* out_report);

const char* rnic_dpi_replay_diff_field(void* session);

const char* rnic_dpi_replay_diff_message(void* session);

void rnic_dpi_replay_close(void* session);

/* Whole-file convenience runner built on rnic_dpi_replay_open and
 * rnic_dpi_replay_step. Copies final counters when `out_counters` or
 * `out_nic_counters` are non-NULL. */
int32_t rnic_dpi_replay_trace_file(
    const char* trace_path,
    const rnic_dpi_replay_options* options,
    const char* caller_profile_name,
    const char* caller_derived_from,
    const rnic_dpi_profile_params* caller_profile,
    rnic_dpi_replay_report* out_report,
    rnic_dpi_counter_set* out_counters,
    rnic_dpi_nic_counter_set* out_nic_counters);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* SIMLLM_RNIC_RNIC_CMODEL_DPI_H */
