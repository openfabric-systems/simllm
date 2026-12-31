#ifndef SIMLLM_RNIC_RNIC_CMODEL_C_H
#define SIMLLM_RNIC_RNIC_CMODEL_C_H

/*
 * C-linkage facade over the native RNIC golden model.
 *
 * This is the boundary an RTL testbench drives through DPI-C. Everything it
 * exposes is a plain struct of fixed-width integers with picosecond
 * timestamps, no exception ever crosses the boundary, and the caller owns the
 * clock exactly as the C++ device requires: deliver external events, then
 * progress, then poll.
 *
 * Determinism is a contract. The same stimulus sequence against the same
 * profile and configuration produces byte-identical traces, so a trace
 * recorded from a simulation run is the expected-result file for the
 * testbench and a divergence localizes to the first differing line.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SIMLLM_RNIC_CM_ABI_VERSION 1u
#define SIMLLM_RNIC_CM_NAME_BYTES 32u

/* Status codes. Every entry point reports failure instead of throwing. */
enum {
    RNIC_CM_OK = 0,
    RNIC_CM_ERROR_ARGUMENT = 1,
    RNIC_CM_ERROR_STATE = 2,
    RNIC_CM_ERROR_SQ_FULL = 3,
    RNIC_CM_ERROR_UNSUPPORTED = 4,
    RNIC_CM_ERROR_INTERNAL = 5,
    RNIC_CM_NO_EVENT = 6
};

/* Completion status, mirroring the native CompletionStatus. */
enum {
    RNIC_CM_COMPLETION_SUCCESS = 0,
    RNIC_CM_COMPLETION_TRANSPORT_ERROR = 1,
    RNIC_CM_COMPLETION_NETWORK_REJECTED = 2
};

/* WQE opcodes for transmit packetization and RoCEv2 header accounting. */
enum {
    RNIC_CM_OPCODE_SEND = 0,
    RNIC_CM_OPCODE_SEND_WITH_IMM = 1,
    RNIC_CM_OPCODE_RDMA_WRITE = 2,
    RNIC_CM_OPCODE_RDMA_WRITE_WITH_IMM = 3,
    RNIC_CM_OPCODE_UD_SEND = 4,
    RNIC_CM_OPCODE_UD_SEND_WITH_IMM = 5
};

/* Host-memory object kinds and logical translation stages (BACK-67). */
enum {
    RNIC_CM_MEM_OBJ_QPC_ICM = 0,
    RNIC_CM_MEM_OBJ_SQ_RING = 1,
    RNIC_CM_MEM_OBJ_RQ_RING = 2,
    RNIC_CM_MEM_OBJ_CQ_RING = 3,
    RNIC_CM_MEM_OBJ_DOORBELL_RECORD = 4,
    RNIC_CM_MEM_OBJ_DATA_REGION = 5,
    RNIC_CM_MEM_OBJ_DESCRIPTOR_QUEUE = 6
};

enum {
    RNIC_CM_MEM_STAGE_NONE = 0,
    RNIC_CM_MEM_STAGE_QUEUE_PAGE_LIST = 1,
    RNIC_CM_MEM_STAGE_MKEY = 2,
    RNIC_CM_MEM_STAGE_MPT = 3,
    RNIC_CM_MEM_STAGE_MTT = 4
};

/* Packet kinds, mirroring the native NetworkPacketKind subset the transmit
 * path can emit and the receive path can be handed. */
enum {
    RNIC_CM_PACKET_DATA = 0,
    RNIC_CM_PACKET_RETRANSMISSION = 1,
    RNIC_CM_PACKET_ACK = 2,
    RNIC_CM_PACKET_NAK = 3,
    RNIC_CM_PACKET_CNP = 4,
    RNIC_CM_PACKET_PFC = 5,
    RNIC_CM_PACKET_RNR_NAK = 6
};

/* Transport service of a received packet. Reliable connections carry a
 * sequence number the responder checks; unreliable datagrams do not, which is
 * exactly why their loss leaves no trace. */
enum {
    RNIC_CM_SERVICE_RC = 0,
    RNIC_CM_SERVICE_UD = 1
};

/* What the receive pipeline did with one presented packet. */
enum {
    RNIC_CM_RX_DELIVERED = 0,
    RNIC_CM_RX_DISCARDED_SILENTLY = 1,
    RNIC_CM_RX_DISCARDED_OUT_OF_SEQUENCE = 2,
    RNIC_CM_RX_DISCARDED_DUPLICATE = 3,
    RNIC_CM_RX_DISCARDED_RNR = 4
};

/* Opt-in receive-side RTL refinement flags (BACK-64). */
enum {
    RNIC_CM_RX_REFINE_NONE = 0,
    RNIC_CM_RX_REFINE_WRITE_ONLY_COUNTER = 1,
    RNIC_CM_RX_REFINE_ACK_MSN = 2,
    RNIC_CM_RX_REFINE_ACK_COALESCING = 4,
    RNIC_CM_RX_REFINE_RQ_RNR = 8,
    RNIC_CM_RX_REFINE_ALL = 15
};

/* Event kinds the caller may deliver. The packet kinds require an ABI v2
 * configuration; the extent kinds require an ABI v1 one.
 * RNIC_CM_EVENT_CNP_RECEIVED and RNIC_CM_EVENT_RATE_UPDATED require the
 * congestion-control configuration and reach the reaction point (`token`
 * carries the target rate in bits per second for RNIC_CM_EVENT_RATE_UPDATED).
 * RNIC_CM_EVENT_PFC_PAUSED and RNIC_CM_EVENT_PFC_RESUMED require `pfc_enabled`
 * on the profile plus packetization (`token` carries pause duration in
 * picoseconds for RNIC_CM_EVENT_PFC_PAUSED, where 0 pauses until an explicit
 * resume, and must be 0 on RNIC_CM_EVENT_PFC_RESUMED).
 * RNIC_CM_EVENT_ECN_MARKED stays refused with RNIC_CM_ERROR_UNSUPPORTED because
 * the measured fabric never marks and accepting a mark would let a study invent
 * one. */
enum {
    RNIC_CM_EVENT_EXTENT_DELIVERED = 1,
    RNIC_CM_EVENT_EXTENT_DROPPED = 2,
    RNIC_CM_EVENT_PACKET_TX_FINISHED = 3,
    RNIC_CM_EVENT_PACKET_RX_ARRIVED = 4,
    RNIC_CM_EVENT_PACKET_DELIVERED = 5,
    RNIC_CM_EVENT_PACKET_DROPPED = 6,
    RNIC_CM_EVENT_ECN_MARKED = 7,
    RNIC_CM_EVENT_CNP_RECEIVED = 8,
    RNIC_CM_EVENT_PFC_PAUSED = 9,
    RNIC_CM_EVENT_PFC_RESUMED = 10,
    RNIC_CM_EVENT_RATE_UPDATED = 11
};

/* Drop evidence, mirroring the native DropLocation and DropReason. A dropped
 * event must carry both. */
enum {
    RNIC_CM_DROP_LOCATION_NONE = 0,
    RNIC_CM_DROP_LOCATION_TX_PORT = 1,
    RNIC_CM_DROP_LOCATION_FABRIC = 2,
    RNIC_CM_DROP_LOCATION_RX_PORT = 3
};

enum {
    RNIC_CM_DROP_REASON_NONE = 0,
    RNIC_CM_DROP_REASON_INJECTED = 1,
    RNIC_CM_DROP_REASON_QUEUE_OVERFLOW = 2,
    RNIC_CM_DROP_REASON_LINK_DOWN = 3,
    RNIC_CM_DROP_REASON_POLICY_REJECTED = 4
};

typedef struct rnic_cm_device rnic_cm_device;
typedef struct rnic_cm_nic_pacer rnic_cm_nic_pacer;

typedef struct rnic_cm_nic_pacer_counters {
    uint32_t version;
    uint32_t attached_qps;
    uint64_t packets_arbitrated;
    uint64_t messages_arbitrated;
    uint64_t wire_bytes_arbitrated;
    uint64_t arbiter_stalls;
} rnic_cm_nic_pacer_counters;

/*
 * The hardware parameter set. This is the value view of the native
 * RnicHwProfile: the evidence class of each field lives on the native record,
 * which the facade recovers when the supplied values match a preset exactly.
 * A parameter set that does not match a preset is adopted as declared, which
 * is what a caller-chosen value is.
 */
typedef struct rnic_cm_profile {
    uint32_t version;
    uint32_t derived_link_factor;
    char name[SIMLLM_RNIC_CM_NAME_BYTES];
    char derived_from[SIMLLM_RNIC_CM_NAME_BYTES];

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
    uint8_t recovery;      /* 0 go-back-N, 1 selective repeat */
    uint8_t ack_coalescing;
    uint8_t dcqcn_enabled;
    uint8_t ecn_stamp;     /* 0 not-ECT, 1 ECT(0), 2 ECT(1) */
    uint8_t pfc_enabled;
    uint8_t global_pause_tx;
    uint8_t pause_propagates;
    uint8_t firmware_counter_variant; /* 0 fw 16.32, 1 fw 16.31 */
    uint8_t exact_wire_headers;       /* 0 flat wire_header_bytes, 1 exact RoCEv2 */
    uint8_t reserved[6];

    /* The congestion-control parameters, appended so every field above keeps
     * its offset and an ABI v1 caller that only reads those keeps working.
     * `np_cnp_threshold_bytes` is the ingress occupancy at or above which an
     * arriving packet is treated as having observed congestion, which on a
     * fabric that never marks is the only place congestion can be observed at
     * all. The rest is the reaction point: the alpha recursion in parts per
     * million, one additive increase step over one interval, and the rate a
     * cut may never go below. */
    uint64_t np_cnp_threshold_bytes;
    uint64_t dcqcn_alpha_init_ppm;
    uint64_t dcqcn_alpha_gain_ppm;
    uint64_t dcqcn_rate_increase_step_bps;
    uint64_t dcqcn_rate_increase_interval_ps;
    uint64_t dcqcn_rate_floor_bps;
} rnic_cm_profile;

typedef struct rnic_cm_config {
    uint32_t version;
    uint32_t qpn;
    uint32_t source;
    uint32_t reserved0;
    uint64_t policy_context_token;
    uint64_t sq_depth;
    uint64_t cq_depth;
    /* 0 selects the flow-extent port (network ABI v1). 1 selects the
     * transmit pipeline and its per-packet port (network ABI v2). */
    uint8_t packetization;
    uint8_t trace_enabled;
    /* 1 selects the receive pipeline (ingress meter plus receive processor)
     * and the requester transport, which requires packetization. 0 is the
     * identity default: the receive entry point fails closed and a dropped
     * packet ends its work request with a transport error, exactly as before
     * this byte was spent. It comes out of the reserved block, so the
     * structure keeps every offset and its size. */
    uint8_t receive;
    /* Selects the firmware counter variant of the requester: 0 is fw 16.32,
     * which reports zero on `local_ack_timeout_err`, and 1 is fw 16.31, which
     * counts. Ignored without `receive`. */
    uint8_t firmware_counter_variant;
    /* 1 selects the congestion-control block: the notification point on the
     * receive side and the reaction point in front of the transmit pacer. It
     * requires `receive`. 0 is the identity default, which is the slice-C
     * behaviour to the bit: nothing is notified, nothing reacts, and a
     * congestion-notification event is refused rather than absorbed. It comes
     * out of the reserved block, so the structure keeps every offset and its
     * size. */
    uint8_t congestion_control;
    /* How many queue pairs share this endpoint's port. 0 and 1 both mean the
     * endpoint owns the whole port, which is the identity default and the only
     * value that existed before this byte was spent. A larger value divides
     * the per-queue-pair transmit ceiling and the reaction point's ceiling by
     * it, so N endpoint objects standing for the N queue pairs of one sender
     * together offer one port's worth of traffic instead of N.
     *
     * This is a stand-in for per-NIC arbitration across the queue pairs of one
     * endpoint, which is BACK-56's remaining clause. It gives each queue pair
     * the equal share a fair arbiter would give it at saturation and nothing
     * more: it cannot model one queue pair borrowing another's idle capacity.
     * A study that uses it says so. It comes out of the reserved block, so the
     * structure keeps every offset and its size. */
    uint8_t queue_pairs_per_port;
    /* Bitmask of RNIC_CM_RX_REFINE_* opt-in responder RTL refinements
     * (BACK-64). Requires `receive == 1`; 0 keeps calibrated slice-C and
     * slice-D behaviour unchanged. */
    uint8_t receive_refinements;
    /* 1 selects dual-gated 5-stage DCQCN recovery with target-rate capture and
     * slow-restart tracking (BACK-66). Requires `congestion_control == 1`; 0
     * keeps legacy linear additive recovery unchanged. */
    uint8_t staged_dcqcn;
    /* 0 means the send queue itself is the bound. */
    uint64_t max_inflight_wqes;
    /* 0 means no byte bound. */
    uint64_t max_inflight_bytes;
    /* The operating segmentation size. 0 uses the profile's MTU. The
     * profile's MTU stays the calibration MTU that defines the effective wire
     * rate, so running at a smaller MTU pays more header bytes on the same
     * wire instead of silently speeding the wire up. */
    uint64_t mtu_bytes;
    /* 0 uses the profile's max_inflight_packets (0 means no packet bound). */
    uint64_t max_inflight_packets;
} rnic_cm_config;

#define SIMLLM_RNIC_CM_HOST_MEMORY_VERSION 1u

typedef struct rnic_cm_host_memory_config {
    uint32_t version;
    uint32_t mkey;
    uint64_t data_allocation_id;
    uint64_t page_size_bytes;
    uint64_t page_count;
} rnic_cm_host_memory_config;

#define SIMLLM_RNIC_CM_RX_SERVICE_VERSION 1u

enum {
    RNIC_CM_RX_SERVICE_FLUID = 0,
    RNIC_CM_RX_SERVICE_SERIALIZED_PACKET_BEATS = 1,
    RNIC_CM_RX_READY_CONTINUOUS = 0
};

/* An additive construction option; original ABI1 structures keep their size.
 * Fluid mode requires zero geometry. Serialized mode never reads DUT state. */
typedef struct rnic_cm_rx_service_config {
    uint32_t version;
    uint32_t mode;
    uint32_t ready_semantics;
    uint32_t reserved0;
    uint64_t beat_bytes;
    uint64_t period_ps;
    uint64_t phase_ps;
    uint64_t token_capacity_bytes;
} rnic_cm_rx_service_config;

typedef struct rnic_cm_wqe {
    uint64_t wr_id;
    uint64_t flow_id;
    uint64_t payload_bytes;
    uint32_t flow_tag;
    uint32_t destination;
    uint32_t sge_count;
    uint8_t traffic_class;
    uint8_t opcode;   /* 0 send */
    uint8_t signaled;
    uint8_t reserved[5];
} rnic_cm_wqe;

typedef struct rnic_cm_doorbell_batch {
    uint64_t batch_id;
    uint64_t wqe_count;
    uint64_t rung_at_ps;
    uint64_t observed_at_ps;
} rnic_cm_doorbell_batch;

typedef struct rnic_cm_packet {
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
    /* Both come out of the reserved block, so the structure keeps every
     * offset and its size. `service` selects the responder's sequence check
     * and `last_of_message` is what makes the responder count a completed
     * request. */
    uint8_t service;
    uint8_t last_of_message;
} rnic_cm_packet;

/* What the receive pipeline did with one packet handed to `rnic_cm_rx_packet`,
 * and the reply it made. A silent discard makes no reply at all, which is the
 * whole point of it. */
typedef struct rnic_cm_rx_result {
    uint32_t outcome;
    uint32_t has_reply;
    uint32_t reply_kind;
    uint32_t reply_psn;
    uint64_t reply_wire_bytes;
    uint64_t ingress_occupancy_bytes;
    /* The congestion notification the notification point raised for this
     * packet's queue pair, appended so every field above keeps its offset. It
     * is independent of the reply: a packet can be acknowledged and notified
     * at once, and a packet the ingress meter discards can still be notified,
     * which is what makes an overflowing receiver the loudest one. The caller
     * carries it back to `cnp_source` as an RNIC_CM_EVENT_CNP_RECEIVED event,
     * because a notification is a control event and names no attempt. */
    uint32_t has_cnp;
    uint32_t cnp_source;
    uint32_t cnp_qpn;
    /* 24-bit RoCEv2 AETH Message Sequence Number when RNIC_CM_RX_REFINE_ACK_MSN
     * is enabled; 0 otherwise (BACK-64). */
    uint32_t reply_msn;
} rnic_cm_rx_result;

typedef struct rnic_cm_event_info {
    uint32_t kind;
    uint32_t drop_location;
    uint32_t drop_reason;
    uint32_t ecn_marked;
    uint64_t token;
} rnic_cm_event_info;

typedef struct rnic_cm_cqe {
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
} rnic_cm_cqe;

typedef struct rnic_cm_counter_set {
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
    /* Transmit-pipeline counters. They stay zero without packetization. */
    uint64_t tx_packets;
    uint64_t tx_payload_bytes;
    uint64_t tx_wire_bytes;
    uint64_t tx_window_stalls;
    uint64_t tx_pacer_stalls;
    uint64_t tx_inflight_wqes;
    uint64_t tx_inflight_bytes;
    uint64_t tx_packets_dropped;
    /* Releases the caller forced later than the instant the pipeline had
     * already announced. Nonzero means the caller did not step to the times
     * it was given, which voids a pacing measurement. */
    uint64_t tx_late_releases;
    /* Live outstanding packet slots currently on the wire (BACK-63). */
    uint64_t tx_inflight_packets;
} rnic_cm_counter_set;

/*
 * The observable-state facade, spelled the way the real NIC spells it. It is
 * a separate structure with a separate entry point on purpose: the counter set
 * above is the model's own bookkeeping and this one is what a detection tool
 * reads, so extending one must never move a field of the other.
 *
 * Three groups are inert because silicon reports them inert, not because the
 * model forgot them: `np_ecn_marked_roce_packets` stays zero while CNPs are
 * generated, `rx_pause_ctrl_phy` and `rx_global_pause` stay zero on campaign
 * profiles (`pfc_enabled == 0`) because no peer ever receives a pause frame
 * (only a caller-enabled `pfc_enabled == 1` profile counts explicit incoming
 * PFC pauses on `rx_pause_ctrl_phy`), and `rx_out_of_buffer` with the two
 * `outbound_pci_stalled_*` counters stay zero because receive overflow lands
 * on `rx_discards_phy` instead.
 */
typedef struct rnic_cm_nic_counter_set {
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

    /* Receive-pipeline bookkeeping the NIC does not expose but a study needs
     * to separate one discard cause from another. */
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

    /* Congestion-control bookkeeping the NIC does not expose but a study needs
     * to see the loop working. Appended, so every field above keeps its
     * offset. `np_cnps_suppressed` is the difference between what the meter saw
     * and what the wire carried, which is what makes the measured notification
     * rate a property of the limiter rather than of the arrival rate. */
    uint64_t np_congestion_observed;
    uint64_t np_cnps_suppressed;
    uint64_t rp_current_rate_bps;
    uint64_t rp_min_rate_bps;
    uint64_t rp_alpha_ppm;
    uint64_t rp_rate_cuts;
    uint64_t rp_rate_increases;

    /* Reaction-point internal state counters (BACK-66). */
    uint64_t roce_slow_restart;
    uint64_t roce_slow_restart_trans;
    uint64_t rp_target_rate_bps;
    uint64_t rp_recovery_stage;
    uint64_t rp_alpha_updates;
} rnic_cm_nic_counter_set;

/* Read-only projection of one HostMemoryAccessRecord (BACK-67). */
typedef struct rnic_cm_memory_access_record {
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
} rnic_cm_memory_access_record;

/* Metadata PCIe service-class accounting (MttMpt and QpcIcm; BACK-67). */
typedef struct rnic_cm_metadata_accounting_set {
    uint32_t version;
    uint32_t reserved0;
    uint64_t mtt_mpt_transactions;
    uint64_t mtt_mpt_useful_bytes;
    uint64_t mtt_mpt_transferred_bytes;
    uint64_t mtt_mpt_device_to_host_tlps;
    uint64_t qpc_icm_transactions;
    uint64_t qpc_icm_useful_bytes;
    uint64_t qpc_icm_transferred_bytes;
} rnic_cm_metadata_accounting_set;

/* Fills `out` with a named preset ("cx5_100g" or "cx7_400g"). */
int rnic_cm_profile_preset(const char* name, rnic_cm_profile* out);

/* Writes the profile's canonical record hash as a NUL-terminated lowercase
 * hex string. `bytes` must be at least 65. */
int rnic_cm_profile_sha256(
    const rnic_cm_profile* profile,
    char* out,
    size_t bytes);

/* Constructs one endpoint. Returns NULL on an invalid profile or config. */
rnic_cm_device* rnic_cm_create(
    const rnic_cm_profile* profile,
    const rnic_cm_config* config);

/* Explicit immutable receive service. Requires receive and packetization;
 * null or unsupported options fail closed. Original create remains fluid. */
rnic_cm_device* rnic_cm_create_with_rx_service(
    const rnic_cm_profile* profile,
    const rnic_cm_config* config,
    const rnic_cm_rx_service_config* service);

/* Constructs an endpoint backed by tracked virtual host memory and PCIe DMA
 * so data-region MKey/MPT/MTT lookups and metadata transactions can be
 * observed through the C facade (BACK-67). */
rnic_cm_device* rnic_cm_create_with_host_memory(
    const rnic_cm_profile* profile,
    const rnic_cm_config* config,
    const rnic_cm_host_memory_config* host_memory);

/* Reconfigures per-QP outstanding-work window limits on an idle packetized
 * endpoint between scenarios (BACK-63). */
int rnic_cm_set_inflight_limits(
    rnic_cm_device* device,
    uint64_t max_inflight_wqes,
    uint64_t max_inflight_bytes,
    uint64_t max_inflight_packets);

/* Configures opt-in responder RTL refinements and ACK coalescing geometry on a
 * receive-enabled endpoint (BACK-64). */
int rnic_cm_set_rx_refinements(
    rnic_cm_device* device,
    uint8_t flags,
    uint32_t ack_coalesce_max_packets,
    uint64_t ack_hold_ps);

/* Posts responder Receive Queue (RQ) credits for inbound RC SEND,
 * SEND_WITH_IMM, and RDMA_WRITE_WITH_IMM requests (BACK-64). */
int rnic_cm_post_recv(
    rnic_cm_device* device,
    uint32_t qpn,
    uint64_t count);

int rnic_cm_rq_available(
    rnic_cm_device* device,
    uint32_t qpn,
    uint64_t* out_available);

/* Shared per-NIC transmit pacer across the queue pairs of one endpoint. Each
 * attached QP must enable packetization, leave `queue_pairs_per_port` at 0 or
 * 1, and match the pacer's NIC wire and message-rate ceilings. */
rnic_cm_nic_pacer* rnic_cm_nic_pacer_create(const rnic_cm_profile* profile);
void rnic_cm_nic_pacer_destroy(rnic_cm_nic_pacer* pacer);
int rnic_cm_nic_pacer_read_counters(
    const rnic_cm_nic_pacer* pacer,
    rnic_cm_nic_pacer_counters* out);
rnic_cm_device* rnic_cm_create_on_nic(
    const rnic_cm_profile* profile,
    const rnic_cm_config* config,
    rnic_cm_nic_pacer* pacer);

int rnic_cm_post(
    rnic_cm_device* device,
    const rnic_cm_wqe* wqe,
    uint64_t now_ps,
    uint64_t* out_wqe_id);

int rnic_cm_post_data_region(
    rnic_cm_device* device,
    const rnic_cm_wqe* wqe,
    uint64_t allocation_id,
    uint32_t mkey,
    uint64_t allocation_offset_bytes,
    uint64_t now_ps,
    uint64_t* out_wqe_id);

int rnic_cm_doorbell(
    rnic_cm_device* device,
    uint64_t now_ps,
    rnic_cm_doorbell_batch* out_batch);

/* Delivers one wire packet to the receive side.
 *
 * A data packet goes through the ingress meter and the receive processor and
 * `out_result`, when it is not NULL, reports the verdict and the responder's
 * reply. An ACK or a NAK goes to the requester transport instead, and
 * `out_result` reports a delivered outcome with no reply of its own.
 *
 * Without the receive configuration this is refused with
 * RNIC_CM_ERROR_UNSUPPORTED rather than silently ignored, so a testbench
 * cannot read silence as a modelled receive path. */
int rnic_cm_rx_packet(
    rnic_cm_device* device,
    const rnic_cm_packet* packet,
    uint64_t now_ps,
    rnic_cm_rx_result* out_result);

/* Delivers one wire packet tagged with its explicit RoCEv2 WQE opcode
 * (`RNIC_CM_OPCODE_*`) for responder opcode-filtered counters and RQ/RNR
 * credit checks (BACK-64). */
int rnic_cm_rx_packet_opcode(
    rnic_cm_device* device,
    const rnic_cm_packet* packet,
    uint8_t opcode,
    uint64_t now_ps,
    rnic_cm_rx_result* out_result);

/* Drains one deferred responder reply flushed by ACK coalescing timer expiry
 * during `rnic_cm_progress` (BACK-64). */
int rnic_cm_rx_pop_reply(
    rnic_cm_device* device,
    uint32_t* out_has_reply,
    rnic_cm_rx_result* out_reply);

int rnic_cm_event(
    rnic_cm_device* device,
    const rnic_cm_event_info* event,
    uint64_t now_ps);

int rnic_cm_progress(
    rnic_cm_device* device,
    uint64_t now_ps,
    uint64_t* out_changes);

/* Reports the next internally scheduled time so a testbench can step exactly.
 * Returns RNIC_CM_NO_EVENT when the endpoint has nothing scheduled. */
int rnic_cm_next_event_ps(rnic_cm_device* device, uint64_t* out_now_ps);

int rnic_cm_poll(
    rnic_cm_device* device,
    rnic_cm_cqe* out,
    size_t max_entries,
    uint64_t now_ps,
    size_t* out_count);

/* Drains the packets the endpoint has emitted since the last call. Without
 * packetization one admitted flow extent is reported as one attempt. */
int rnic_cm_tx_next(
    rnic_cm_device* device,
    rnic_cm_packet* out,
    size_t max_packets,
    size_t* out_count);

int rnic_cm_counters(rnic_cm_device* device, rnic_cm_counter_set* out);

/* Reads the NIC-named observable state. Every field is zero without the
 * receive configuration except the transmit wire volume. */
int rnic_cm_nic_counters(
    rnic_cm_device* device,
    rnic_cm_nic_counter_set* out);

/* Named counter inspection across all device, TX, NIC, RX, and CC counters. */
uint32_t rnic_cm_counter_count(void);
const char* rnic_cm_counter_name(uint32_t index);
int rnic_cm_counter(
    rnic_cm_device* device,
    const char* name,
    uint64_t* out_value);

/* Read-only iterator over HostMemoryAccessRecord and metadata accounting. */
int rnic_cm_memory_access_count(
    rnic_cm_device* device,
    uint64_t* out_count);
int rnic_cm_memory_access_at(
    rnic_cm_device* device,
    uint64_t index,
    rnic_cm_memory_access_record* out_record);
int rnic_cm_metadata_accounting(
    rnic_cm_device* device,
    rnic_cm_metadata_accounting_set* out_accounting);

/* Writes the transaction trace: one line per stimulus and per observed
 * transition, each stamped in picoseconds. */
int rnic_cm_trace(rnic_cm_device* device, const char* path);

void rnic_cm_destroy(rnic_cm_device* device);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* SIMLLM_RNIC_RNIC_CMODEL_C_H */
