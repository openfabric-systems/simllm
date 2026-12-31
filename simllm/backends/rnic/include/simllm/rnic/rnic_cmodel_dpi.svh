`ifndef SIMLLM_RNIC_RNIC_CMODEL_DPI_SVH
`define SIMLLM_RNIC_RNIC_CMODEL_DPI_SVH

/*
 * IEEE 1800-2017 SystemVerilog DPI-C package for the SimLLM RNIC golden C model.
 *
 * Every typedef struct and import "DPI-C" function below matches
 * `include/simllm/rnic/rnic_cmodel_dpi.h` 1-to-1 in symbol name, argument
 * arity, direction, and explicit 8-byte-aligned zero-padding struct layout.
 */

package rnic_cmodel_dpi_pkg;

    localparam int unsigned SIMLLM_RNIC_CM_ABI_VERSION          = 32'd1;
    localparam int unsigned SIMLLM_RNIC_DPI_ABI_VERSION         = 32'd1;
    localparam int unsigned SIMLLM_RNIC_DPI_DEVICE_COUNTER_COUNT = 32'd26;
    localparam int unsigned SIMLLM_RNIC_DPI_NIC_COUNTER_COUNT   = 32'd48;
    localparam int unsigned SIMLLM_RNIC_DPI_TOTAL_COUNTER_COUNT = 32'd74;

    localparam byte unsigned RNIC_CM_RX_REFINE_NONE               = 8'd0;
    localparam byte unsigned RNIC_CM_RX_REFINE_WRITE_ONLY_COUNTER = 8'd1;
    localparam byte unsigned RNIC_CM_RX_REFINE_ACK_MSN            = 8'd2;
    localparam byte unsigned RNIC_CM_RX_REFINE_ACK_COALESCING     = 8'd4;
    localparam byte unsigned RNIC_CM_RX_REFINE_RQ_RNR             = 8'd8;
    localparam byte unsigned RNIC_CM_RX_REFINE_ALL                = 8'd15;

    localparam int RNIC_CM_OK                = 0;
    localparam int RNIC_CM_ERROR_ARGUMENT    = 1;
    localparam int RNIC_CM_ERROR_STATE       = 2;
    localparam int RNIC_CM_ERROR_SQ_FULL     = 3;
    localparam int RNIC_CM_ERROR_UNSUPPORTED = 4;
    localparam int RNIC_CM_ERROR_INTERNAL    = 5;
    localparam int RNIC_CM_NO_EVENT          = 6;

    localparam int unsigned RNIC_DPI_OP_NONE          = 32'd0;
    localparam int unsigned RNIC_DPI_OP_CREATE        = 32'd1;
    localparam int unsigned RNIC_DPI_OP_RX_SERVICE    = 32'd2;
    localparam int unsigned RNIC_DPI_OP_POST          = 32'd3;
    localparam int unsigned RNIC_DPI_OP_DOORBELL      = 32'd4;
    localparam int unsigned RNIC_DPI_OP_RX_PACKET     = 32'd5;
    localparam int unsigned RNIC_DPI_OP_RX_TRANSPORT  = 32'd6;
    localparam int unsigned RNIC_DPI_OP_RX_CONTROL    = 32'd7;
    localparam int unsigned RNIC_DPI_OP_EVENT         = 32'd8;
    localparam int unsigned RNIC_DPI_OP_PROGRESS      = 32'd9;
    localparam int unsigned RNIC_DPI_OP_PACKET        = 32'd10;
    localparam int unsigned RNIC_DPI_OP_CQE           = 32'd11;
    localparam int unsigned RNIC_DPI_OP_POLL          = 32'd12;
    localparam int unsigned RNIC_DPI_OP_COUNTER_CHECK = 32'd13;

    localparam int unsigned RNIC_DPI_DIFF_NONE                  = 32'd0;
    localparam int unsigned RNIC_DPI_DIFF_PARSE                 = 32'd1;
    localparam int unsigned RNIC_DPI_DIFF_HEADER                = 32'd2;
    localparam int unsigned RNIC_DPI_DIFF_TIMESTAMP             = 32'd3;
    localparam int unsigned RNIC_DPI_DIFF_FIELD                 = 32'd4;
    localparam int unsigned RNIC_DPI_DIFF_MISSING_TRANSITION    = 32'd5;
    localparam int unsigned RNIC_DPI_DIFF_UNEXPECTED_TRANSITION = 32'd6;
    localparam int unsigned RNIC_DPI_DIFF_COUNTER               = 32'd7;
    localparam int unsigned RNIC_DPI_DIFF_STATUS                = 32'd8;
    localparam int unsigned RNIC_DPI_DIFF_IO                    = 32'd9;

    typedef struct {
        int unsigned     version;
        int unsigned     derived_link_factor;

        longint unsigned link_bps;
        longint unsigned goodput_bps;
        longint unsigned mtu_bytes;
        longint unsigned wire_header_bytes;

        longint unsigned t_eff_ps;
        longint unsigned wire_round_trip_floor_ps;
        longint unsigned doorbell_service_ps;
        longint unsigned wqe_fetch_service_ps;
        longint unsigned qpc_lookup_service_ps;
        longint unsigned scheduler_service_ps;
        longint unsigned cqe_write_service_ps;

        longint unsigned sq_depth;
        longint unsigned max_inflight_bytes;
        longint unsigned max_inflight_packets;

        longint unsigned tx_pps_per_qp;
        longint unsigned tx_pps_per_nic;
        longint unsigned rx_pps_per_qp_rc;
        longint unsigned rx_pps_per_qp_ud;
        longint unsigned rx_pps_per_nic;

        longint unsigned rx_ingress_bytes;
        longint unsigned rx_drain_bps;
        longint unsigned internal_budget_bps;
        longint unsigned rto_ps;
        longint unsigned cnp_min_interval_ps;
        longint unsigned dcqcn_alpha_update_ps;
        longint unsigned dcqcn_rate_reduce_ps;
        longint unsigned dcqcn_byte_reset;
        longint unsigned dcqcn_rate_step_bps;
        longint unsigned selective_repeat_window;

        byte unsigned    loopback_priority;
        byte unsigned    recovery;
        byte unsigned    ack_coalescing;
        byte unsigned    dcqcn_enabled;
        byte unsigned    ecn_stamp;
        byte unsigned    pfc_enabled;
        byte unsigned    global_pause_tx;
        byte unsigned    pause_propagates;
        byte unsigned    firmware_counter_variant;
        byte unsigned    exact_wire_headers;
        byte unsigned    reserved1;
        byte unsigned    reserved2;
        int unsigned     reserved3;

        longint unsigned np_cnp_threshold_bytes;
        longint unsigned dcqcn_alpha_init_ppm;
        longint unsigned dcqcn_alpha_gain_ppm;
        longint unsigned dcqcn_rate_increase_step_bps;
        longint unsigned dcqcn_rate_increase_interval_ps;
        longint unsigned dcqcn_rate_floor_bps;
    } rnic_dpi_profile_params_t;

    typedef struct {
        int unsigned     version;
        int unsigned     qpn;
        int unsigned     source;
        int unsigned     reserved0;
        longint unsigned policy_context_token;
        longint unsigned sq_depth;
        longint unsigned cq_depth;
        byte unsigned    packetization;
        byte unsigned    trace_enabled;
        byte unsigned    receive;
        byte unsigned    firmware_counter_variant;
        byte unsigned    congestion_control;
        byte unsigned    queue_pairs_per_port;
        byte unsigned    receive_refinements;
        byte unsigned    staged_dcqcn;
        longint unsigned max_inflight_wqes;
        longint unsigned max_inflight_bytes;
        longint unsigned mtu_bytes;
        longint unsigned max_inflight_packets;
    } rnic_dpi_config_t;

    typedef struct {
        int unsigned     version;
        int unsigned     mkey;
        longint unsigned data_allocation_id;
        longint unsigned page_size_bytes;
        longint unsigned page_count;
    } rnic_dpi_host_memory_config_t;

    typedef struct {
        int unsigned     version;
        int unsigned     mode;
        int unsigned     ready_semantics;
        int unsigned     reserved0;
        longint unsigned beat_bytes;
        longint unsigned period_ps;
        longint unsigned phase_ps;
        longint unsigned token_capacity_bytes;
    } rnic_dpi_rx_service_config_t;

    typedef struct {
        longint unsigned wr_id;
        longint unsigned flow_id;
        longint unsigned payload_bytes;
        int unsigned     flow_tag;
        int unsigned     destination;
        int unsigned     sge_count;
        byte unsigned    traffic_class;
        byte unsigned    opcode;
        byte unsigned    signaled;
        byte unsigned    reserved0;
        int unsigned     reserved1;
        int unsigned     reserved2;
    } rnic_dpi_wqe_t;

    typedef struct {
        longint unsigned batch_id;
        longint unsigned wqe_count;
        longint unsigned rung_at_ps;
        longint unsigned observed_at_ps;
    } rnic_dpi_doorbell_batch_t;

    typedef struct {
        longint unsigned token;
        longint unsigned wqe_id;
        longint unsigned wr_id;
        longint unsigned payload_offset_bytes;
        longint unsigned payload_bytes;
        longint unsigned wire_bytes;
        longint unsigned issued_at_ps;
        int unsigned     qpn;
        int unsigned     destination;
        int unsigned     psn;
        int unsigned     packet_index;
        int unsigned     packet_count;
        byte unsigned    kind;
        byte unsigned    traffic_class;
        byte unsigned    service;
        byte unsigned    last_of_message;
    } rnic_dpi_packet_t;

    typedef struct {
        int unsigned     outcome;
        int unsigned     has_reply;
        int unsigned     reply_kind;
        int unsigned     reply_psn;
        longint unsigned reply_wire_bytes;
        longint unsigned ingress_occupancy_bytes;
        int unsigned     has_cnp;
        int unsigned     cnp_source;
        int unsigned     cnp_qpn;
        int unsigned     reply_msn;
    } rnic_dpi_rx_result_t;

    typedef struct {
        int unsigned     kind;
        int unsigned     drop_location;
        int unsigned     drop_reason;
        int unsigned     ecn_marked;
        longint unsigned token;
    } rnic_dpi_event_info_t;

    typedef struct {
        longint unsigned cqe_sequence;
        longint unsigned wr_id;
        longint unsigned wqe_id;
        longint unsigned sq_sequence;
        longint unsigned byte_count;
        longint unsigned visible_at_ps;
        longint unsigned polled_at_ps;
        int unsigned     qpn;
        int unsigned     status;
        int unsigned     opcode;
        int unsigned     valid_fields;
    } rnic_dpi_cqe_t;

    typedef struct {
        int unsigned     version;
        int unsigned     reserved0;
        longint unsigned posted_wqes;
        longint unsigned sq_full_rejections;
        longint unsigned doorbells;
        longint unsigned doorbelled_wqes;
        longint unsigned network_submit_attempts;
        longint unsigned network_accepted;
        longint unsigned network_busy;
        longint unsigned network_rejected;
        longint unsigned network_delivered;
        longint unsigned network_dropped;
        longint unsigned cqes_visible;
        longint unsigned cqes_polled;
        longint unsigned cq_overruns;
        longint unsigned sq_reclaimed_wqes;
        longint unsigned sq_high_watermark;
        longint unsigned cq_high_watermark;
        longint unsigned tx_packets;
        longint unsigned tx_payload_bytes;
        longint unsigned tx_wire_bytes;
        longint unsigned tx_window_stalls;
        longint unsigned tx_pacer_stalls;
        longint unsigned tx_inflight_wqes;
        longint unsigned tx_inflight_bytes;
        longint unsigned tx_packets_dropped;
        longint unsigned tx_late_releases;
        longint unsigned tx_inflight_packets;
    } rnic_dpi_counter_set_t;

    typedef struct {
        int unsigned     version;
        int unsigned     reserved0;
        longint unsigned packet_seq_err;
        longint unsigned roce_adp_retrans;
        longint unsigned roce_slow_restart_cnps;
        longint unsigned local_ack_timeout_err;
        longint unsigned rp_cnp_handled;
        longint unsigned rp_cnp_ignored;
        longint unsigned out_of_sequence;
        longint unsigned duplicate_request;
        longint unsigned rx_discards_phy;
        longint unsigned rx_prio0_discards;
        longint unsigned tx_pause_ctrl_phy;
        longint unsigned tx_global_pause;
        longint unsigned np_cnp_sent;
        longint unsigned rx_write_requests;
        longint unsigned rx_packets_phy;
        longint unsigned rx_bytes_phy;
        longint unsigned tx_packets_phy;
        longint unsigned tx_bytes_phy;
        longint unsigned np_ecn_marked_roce_packets;
        longint unsigned rx_pause_ctrl_phy;
        longint unsigned rx_global_pause;
        longint unsigned rx_out_of_buffer;
        longint unsigned outbound_pci_stalled_rd;
        longint unsigned outbound_pci_stalled_wr;
        longint unsigned rx_packets_offered;
        longint unsigned rx_packets_delivered;
        longint unsigned rx_discards_meter;
        longint unsigned rx_discards_rate;
        longint unsigned rx_discards_sequence;
        longint unsigned rx_payload_bytes_delivered;
        longint unsigned rx_ingress_occupancy_bytes;
        longint unsigned rx_ingress_high_watermark_bytes;
        longint unsigned tx_packets_retransmitted;
        longint unsigned tx_recovery_episodes;
        longint unsigned tx_timeouts;
        longint unsigned tx_stale_terminals;
        longint unsigned np_congestion_observed;
        longint unsigned np_cnps_suppressed;
        longint unsigned rp_current_rate_bps;
        longint unsigned rp_min_rate_bps;
        longint unsigned rp_alpha_ppm;
        longint unsigned rp_rate_cuts;
        longint unsigned rp_rate_increases;
        longint unsigned roce_slow_restart;
        longint unsigned roce_slow_restart_trans;
        longint unsigned rp_target_rate_bps;
        longint unsigned rp_recovery_stage;
        longint unsigned rp_alpha_updates;
    } rnic_dpi_nic_counter_set_t;

    typedef struct {
        longint unsigned allocation_id;
        int unsigned     mkey;
        int unsigned     object_kind;
        longint unsigned page_index;
        int unsigned     client_id;
        int unsigned     stage_count;
        longint unsigned client_token;
        int unsigned     stage_0;
        int unsigned     stage_1;
        int unsigned     stage_2;
        int unsigned     translation_tx_count;
        longint unsigned translation_tx_id_0;
        longint unsigned translation_tx_id_1;
        longint unsigned access_transaction_id;
        longint unsigned submitted_at_ps;
        longint unsigned completed_at_ps;
    } rnic_dpi_memory_access_record_t;

    typedef struct {
        int unsigned     version;
        int unsigned     reserved0;
        longint unsigned mtt_mpt_transactions;
        longint unsigned mtt_mpt_useful_bytes;
        longint unsigned mtt_mpt_transferred_bytes;
        longint unsigned mtt_mpt_device_to_host_tlps;
        longint unsigned qpc_icm_transactions;
        longint unsigned qpc_icm_useful_bytes;
        longint unsigned qpc_icm_transferred_bytes;
    } rnic_dpi_metadata_accounting_set_t;

    typedef struct {
        int unsigned     version;
        int unsigned     use_caller_profile;
        int unsigned     has_config_overrides;
        byte unsigned    receive;
        byte unsigned    firmware_counter_variant;
        byte unsigned    congestion_control;
        byte unsigned    queue_pairs_per_port;
        longint unsigned source;
        longint unsigned policy_context_token;
        longint unsigned max_inflight_wqes;
        longint unsigned max_inflight_bytes;
        longint unsigned mtu_bytes;
        longint unsigned default_rx_last_of_message;
        longint unsigned max_inflight_packets;
        byte unsigned    receive_refinements;
        byte unsigned    staged_dcqcn;
        byte unsigned    reserved0;
        byte unsigned    reserved1;
        int unsigned     reserved2;
    } rnic_dpi_replay_options_t;

    typedef struct {
        int unsigned     status;
        int unsigned     diff_kind;
        longint unsigned lines_replayed;
        longint unsigned transactions_compared;
        longint unsigned counter_checks_performed;
        longint unsigned first_diff_line;
        longint unsigned expected_value;
        longint unsigned actual_value;
    } rnic_dpi_replay_report_t;

    typedef struct {
        longint unsigned           line_number;
        longint unsigned           timestamp_ps;
        int unsigned               op_kind;
        int unsigned               at_eof;
        rnic_dpi_counter_set_t     counters;
        rnic_dpi_nic_counter_set_t nic_counters;
    } rnic_dpi_step_record_t;

    import "DPI-C" function int rnic_dpi_profile_preset(
        input  string                    name,
        output rnic_dpi_profile_params_t out_params
    );

    import "DPI-C" function chandle rnic_dpi_create_preset(
        input string            preset_name,
        input rnic_dpi_config_t config_in
    );

    import "DPI-C" function chandle rnic_dpi_create_preset_with_rx_service(
        input string                       preset_name,
        input rnic_dpi_config_t            config_in,
        input rnic_dpi_rx_service_config_t service_in
    );

    import "DPI-C" function chandle rnic_dpi_create(
        input string                    profile_name,
        input string                    derived_from,
        input rnic_dpi_profile_params_t profile_in,
        input rnic_dpi_config_t         config_in
    );

    import "DPI-C" function chandle rnic_dpi_create_with_rx_service(
        input string                       profile_name,
        input string                       derived_from,
        input rnic_dpi_profile_params_t    profile_in,
        input rnic_dpi_config_t            config_in,
        input rnic_dpi_rx_service_config_t service_in
    );

    import "DPI-C" function chandle rnic_dpi_create_preset_with_host_memory(
        input string                        preset_name,
        input rnic_dpi_config_t             config_in,
        input rnic_dpi_host_memory_config_t host_memory_in
    );

    import "DPI-C" function chandle rnic_dpi_create_with_host_memory(
        input string                        profile_name,
        input string                        derived_from,
        input rnic_dpi_profile_params_t     profile_in,
        input rnic_dpi_config_t             config_in,
        input rnic_dpi_host_memory_config_t host_memory_in
    );

    import "DPI-C" function void rnic_dpi_destroy(
        input chandle handle
    );

    import "DPI-C" function int rnic_dpi_set_inflight_limits(
        input chandle          handle,
        input longint unsigned max_inflight_wqes,
        input longint unsigned max_inflight_bytes,
        input longint unsigned max_inflight_packets
    );

    import "DPI-C" function int rnic_dpi_set_rx_refinements(
        input chandle          handle,
        input byte unsigned    flags,
        input int unsigned     ack_coalesce_max_packets,
        input longint unsigned ack_hold_ps
    );

    import "DPI-C" function int rnic_dpi_post_recv(
        input chandle          handle,
        input int unsigned     qpn,
        input longint unsigned count
    );

    import "DPI-C" function int rnic_dpi_rq_available(
        input  chandle          handle,
        input  int unsigned     qpn,
        output longint unsigned out_available
    );

    import "DPI-C" function int rnic_dpi_post(
        input  chandle          handle,
        input  rnic_dpi_wqe_t   wqe,
        input  longint unsigned now_ps,
        output longint unsigned out_wqe_id
    );

    import "DPI-C" function int rnic_dpi_post_data_region(
        input  chandle          handle,
        input  rnic_dpi_wqe_t   wqe,
        input  longint unsigned allocation_id,
        input  int unsigned     mkey,
        input  longint unsigned allocation_offset_bytes,
        input  longint unsigned now_ps,
        output longint unsigned out_wqe_id
    );

    import "DPI-C" function int rnic_dpi_doorbell(
        input  chandle                    handle,
        input  longint unsigned           now_ps,
        output rnic_dpi_doorbell_batch_t  out_batch
    );

    import "DPI-C" function int rnic_dpi_rx_packet(
        input  chandle               handle,
        input  rnic_dpi_packet_t     packet,
        input  longint unsigned      now_ps,
        output rnic_dpi_rx_result_t  out_result
    );

    import "DPI-C" function int rnic_dpi_rx_packet_opcode(
        input  chandle               handle,
        input  rnic_dpi_packet_t     packet,
        input  byte unsigned         opcode,
        input  longint unsigned      now_ps,
        output rnic_dpi_rx_result_t  out_result
    );

    import "DPI-C" function int rnic_dpi_rx_pop_reply(
        input  chandle               handle,
        output int unsigned          out_has_reply,
        output rnic_dpi_rx_result_t  out_reply
    );

    import "DPI-C" function int rnic_dpi_event(
        input chandle                 handle,
        input rnic_dpi_event_info_t   event_in,
        input longint unsigned        now_ps
    );

    import "DPI-C" function int rnic_dpi_progress(
        input  chandle          handle,
        input  longint unsigned now_ps,
        output longint unsigned out_changes
    );

    import "DPI-C" function int rnic_dpi_next_event_ps(
        input  chandle          handle,
        output longint unsigned out_now_ps
    );

    import "DPI-C" function int rnic_dpi_poll_one(
        input  chandle          handle,
        input  longint unsigned now_ps,
        output int unsigned     out_has_cqe,
        output rnic_dpi_cqe_t   out_cqe
    );

    import "DPI-C" function int rnic_dpi_tx_pop_one(
        input  chandle             handle,
        output int unsigned        out_has_packet,
        output rnic_dpi_packet_t   out_packet
    );

    import "DPI-C" function int rnic_dpi_counters(
        input  chandle                 handle,
        output rnic_dpi_counter_set_t  out_counters
    );

    import "DPI-C" function int rnic_dpi_nic_counters(
        input  chandle                     handle,
        output rnic_dpi_nic_counter_set_t  out_counters
    );

    import "DPI-C" function int unsigned rnic_dpi_counter_count();

    import "DPI-C" function string rnic_dpi_counter_name_at(
        input int unsigned index
    );

    import "DPI-C" function int rnic_dpi_counter_by_name(
        input  chandle          handle,
        input  string           name,
        output longint unsigned out_value
    );

    import "DPI-C" function int rnic_dpi_memory_access_count(
        input  chandle          handle,
        output longint unsigned out_count
    );

    import "DPI-C" function int rnic_dpi_memory_access_at(
        input  chandle                          handle,
        input  longint unsigned                 index,
        output rnic_dpi_memory_access_record_t  out_record
    );

    import "DPI-C" function int rnic_dpi_metadata_accounting(
        input  chandle                            handle,
        output rnic_dpi_metadata_accounting_set_t out_accounting
    );

    import "DPI-C" function int rnic_dpi_write_trace(
        input chandle handle,
        input string  path
    );

    import "DPI-C" function chandle rnic_dpi_replay_open(
        input string                    trace_path,
        input rnic_dpi_replay_options_t options_in,
        input string                    caller_profile_name,
        input string                    caller_derived_from,
        input rnic_dpi_profile_params_t caller_profile
    );

    import "DPI-C" function int rnic_dpi_replay_step(
        input  chandle                  session,
        output rnic_dpi_step_record_t   out_step,
        output rnic_dpi_replay_report_t out_report
    );

    import "DPI-C" function int rnic_dpi_replay_compare_dut(
        input  chandle                    session,
        input  longint unsigned           dut_timestamp_ps,
        input  rnic_dpi_counter_set_t     dut_counters,
        input  rnic_dpi_nic_counter_set_t dut_nic_counters,
        output rnic_dpi_replay_report_t   out_report
    );

    import "DPI-C" function int rnic_dpi_replay_report_read(
        input  chandle                  session,
        output rnic_dpi_replay_report_t out_report
    );

    import "DPI-C" function string rnic_dpi_replay_diff_field(
        input chandle session
    );

    import "DPI-C" function string rnic_dpi_replay_diff_message(
        input chandle session
    );

    import "DPI-C" function void rnic_dpi_replay_close(
        input chandle session
    );

    import "DPI-C" function int rnic_dpi_replay_trace_file(
        input  string                     trace_path,
        input  rnic_dpi_replay_options_t  options_in,
        input  string                     caller_profile_name,
        input  string                     caller_derived_from,
        input  rnic_dpi_profile_params_t  caller_profile,
        output rnic_dpi_replay_report_t   out_report,
        output rnic_dpi_counter_set_t     out_counters,
        output rnic_dpi_nic_counter_set_t out_nic_counters
    );

endpackage : rnic_cmodel_dpi_pkg

`endif /* SIMLLM_RNIC_RNIC_CMODEL_DPI_SVH */
