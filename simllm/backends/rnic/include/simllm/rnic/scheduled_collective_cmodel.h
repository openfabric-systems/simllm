#ifndef SIMLLM_RNIC_SCHEDULED_COLLECTIVE_CMODEL_H
#define SIMLLM_RNIC_SCHEDULED_COLLECTIVE_CMODEL_H

/*
 * Cycle-level model for schedule-driven packetized collectives, striped
 * dual-endpoint PCIe Gen3/Gen4 DMA bridges, dual-pipe serialized packet-beat
 * receive multiplexers, and single-queue stage-resequenced GPU overlap.
 *
 * All timestamps use integer picoseconds and all cycle counts use integer core
 * clocks so trace replay is bit-exact across platforms and DPI-C testbenches.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SIMLLM_SCHED_COLL_ABI_VERSION 1u

enum {
    SIMLLM_SCHED_COLL_OK = 0,
    SIMLLM_SCHED_COLL_ERR_ARG = 1,
    SIMLLM_SCHED_COLL_ERR_OVERFLOW = 2
};

/* Collective dataflow modes over an N-rank symmetric group. */
enum {
    SIMLLM_SCHED_COLL_FULL_ALLREDUCE = 0,
    SIMLLM_SCHED_COLL_GROUP_TRANSPOSE = 1,
    SIMLLM_SCHED_COLL_OWNER_MULTICAST = 2,
    SIMLLM_SCHED_COLL_OWNER_REDUCE = 3
};

typedef struct simllm_sched_coll_hw_config {
    uint32_t version;
    uint32_t dual_pcie_endpoints;   /* 0: single EP, 1: bit-8 striped dual EP */
    uint32_t rx_pipes;              /* 1 or 2 concurrent 512-bit RX pipes */
    uint32_t frame_beats;           /* 17 beats = 1 header + 16 payload (64 B) */
    uint64_t core_clock_period_ps;  /* 6000 ps = 166.67 MHz */
    uint64_t ep_clock_period_ps;    /* 4000 ps = 250.00 MHz */
    uint64_t calendar_flight_cycles;/* 500 cycles = 3000 ns reservation guard */
    uint64_t wire_flight_cycles;    /* physical wire + switch flight in clocks */
    uint32_t rank_count;            /* 8, 16, 32, 64 */
    uint32_t lanes_per_rank;        /* 4 x 25G default */
    uint64_t lane_rate_bps;         /* 25,000,000,000 bps default */
    uint64_t port_buffer_bytes;     /* 262,144 B switch port window bound */
} simllm_sched_coll_hw_config;

typedef struct simllm_sched_coll_op_result {
    uint64_t groups;
    uint64_t slots_per_group;
    uint64_t slot_cycles;
    uint64_t group_cycles;
    uint64_t lead_cycles;
    uint64_t drain_cycles;
    uint64_t span_cycles;
    uint64_t calendar_interval_cycles;
    uint64_t tb_calendar_cycles;
    uint64_t dma_completion_cycles;
    uint64_t calendar_interval_ps;
    uint64_t dma_completion_ps;
    uint64_t input_bytes_per_rank;
    uint64_t output_bytes_per_rank;
    uint64_t wire_frames_tx_per_rank;
    uint64_t ep0_write_lines;
    uint64_t ep1_write_lines;
    uint32_t ep0_stamps;
    uint32_t ep1_stamps;
    uint64_t peak_switch_backlog_bytes;
    uint32_t tail_amplification_ppm; /* 1000000 = 1.000x deterministic */
    uint32_t reserved0;
} simllm_sched_coll_op_result;

typedef struct simllm_sched_rx_mux_result {
    uint64_t elapsed_cycles;
    uint64_t elapsed_ps;
    uint64_t placed_payload_beats;
    uint64_t payload_bytes;
    uint64_t effective_payload_gbps_milli; /* milli-GB/s (decimal 1e9 B/s) */
    uint64_t bank_write_collisions;
} simllm_sched_rx_mux_result;

typedef struct simllm_sched_stage_desc {
    /* Sequential compute duration on the single GPU command queue BEFORE
     * triggering this stage's collective transfer (per sub-cohort). */
    uint64_t pre_collective_compute_ps;
    /* Independent local GPU compute placed on the same single command queue
     * AFTER kicking this stage's collective transfer and BEFORE the next stage
     * consumes the resequenced result (zero multi-stream contention). */
    uint64_t overlap_local_compute_ps;
    /* Deterministic collective wire + DMA duration for one sub-cohort. */
    uint64_t collective_wire_ps;
} simllm_sched_stage_desc;

typedef struct simllm_sched_stage_overlap_config {
    uint32_t version;
    uint32_t subcohort_count;        /* S >= 1 logical sub-cohorts on 1 queue */
    /* 1,000,000 = 1.000x stage-resequenced implicit time barrier (zero tail).
     * Conventional multi-rank barrier collectives pass > 1,000,000. */
    uint32_t tail_amplification_ppm;
    /* Extra compute slowdown (in ppm) during concurrent comm kernels when
     * GPU SMs execute communication collectives (0 for offloaded hardware). */
    uint32_t sm_contention_ppm;
} simllm_sched_stage_overlap_config;

typedef struct simllm_sched_stage_overlap_result {
    uint64_t total_period_ps;
    uint64_t total_compute_ps;
    uint64_t raw_collective_ps;
    uint64_t amplified_collective_ps;
    uint64_t exposed_collective_ps;
    uint64_t hidden_collective_ps;
    uint32_t overlap_efficiency_ppm;
    uint32_t reserved0;
} simllm_sched_stage_overlap_result;

typedef struct simllm_sched_l7_nullnet_result {
    uint64_t payload_bytes_per_rank;
    uint64_t wire_bytes_per_rank;
    uint64_t frame_count_per_rank;
    uint64_t serialization_ps;
    uint64_t pcie_dma_ps;
    uint64_t propagation_ps;
    uint64_t completion_ps;
    uint64_t pacing_window_bytes;
    uint32_t zero_drop_guaranteed;
    uint32_t tail_amplification_ppm;
} simllm_sched_l7_nullnet_result;

/*
 * Full-duplex PCIe BAR non-posted read-under-write lower service curve and
 * multi-oscillator quartz clock-drift calendar parameters for multi-lap
 * deterministic collective sessions.
 */
typedef struct simllm_sched_coll_duplex_drift_config {
    uint32_t version;
    uint32_t read_under_write_bpc;          /* 16 B/clk lower read service curve */
    uint32_t pre_read_bpc;                  /* 16 B/clk ring prefill rate */
    uint32_t mode1_overflow_bpc;            /* 13 B/clk 7-slot transpose overflow */
    uint64_t source_ring_bytes;             /* 131,072 B (32 x 4,096 B) read ring */
    uint64_t mode1_overflow_tlb_cycles;     /* 1,000 clks BAR page-table refill */
    uint64_t read_rtt_cycles;               /* 200 clks non-posted P2P read RTT */
    uint64_t pre_rtt_cycles;                /* 160 clks tick-0 source pre-read RTT */
    uint64_t flight_ns;                     /* 3,000 ns default, 1,500 ns tuned */
    uint64_t guard_ns;                      /* 3,000 ns default, 1,200 ns tuned */
    uint32_t intra_domain_drift_milli_ppm;  /* 11,300 = 11.30 ppm intra-domain */
    uint32_t cross_domain_drift_milli_ppm;  /* 14,380 = 14.38 ppm cross-domain */
    uint64_t session_horizon_cycles;        /* 150,000,000 clks = 900 ms horizon */
    uint64_t reference_horizon_cycles;      /* 150,000,000 clks reference horizon */
    uint64_t t0_skew_cycles;                /* 155 clks start-edge alignment skew */
    uint64_t wrfence_base_cycles[4];        /* {480, 960, 480, 720} B-ack drain */
    uint64_t wrfence_horizon_drift_cycles;  /* 1,600 clks drift at ref horizon */
    uint64_t gmmu_pte_lead_ps;              /* 18,000,000 ps BAR PTE lead/window */
} simllm_sched_coll_duplex_drift_config;

/*
 * Stage-selective sub-cohort ping-pong + unified-pass stage descriptor on one
 * GPU hardware command queue. Stages with stage_subcohort_count > 1 split rows
 * across sub-cohorts so sub-cohort (s+1) compute hides sub-cohort s wire;
 * stages with stage_subcohort_count == 1 merge all sub-cohorts into one unified
 * pass (avoiding weight duplication on expert-routed stages).
 */
typedef struct simllm_sched_selective_stage_desc {
    uint32_t stage_subcohort_count;
    uint32_t collective_ops_per_subcohort;
    uint64_t pre_collective_compute_ps;
    uint64_t overlap_local_compute_ps;
    uint64_t collective_wire_ps;
} simllm_sched_selective_stage_desc;

typedef struct simllm_sched_selective_stage_overlap_config {
    uint32_t version;
    uint32_t max_subcohorts;
    uint32_t reserve_table_capacity;
    uint32_t tail_amplification_ppm;
    uint32_t sm_contention_ppm;
    uint32_t reserved0;
} simllm_sched_selective_stage_overlap_config;

typedef struct simllm_sched_selective_stage_overlap_result {
    uint64_t total_period_ps;
    uint64_t total_compute_ps;
    uint64_t raw_collective_ps;
    uint64_t amplified_collective_ps;
    uint64_t exposed_collective_ps;
    uint64_t hidden_collective_ps;
    uint32_t total_collective_ops;
    uint32_t fits_reserve_table;
    uint32_t overlap_efficiency_ppm;
    uint32_t reserved0;
} simllm_sched_selective_stage_overlap_result;

void simllm_sched_coll_default_hw_config(simllm_sched_coll_hw_config* out_cfg);

void simllm_sched_coll_default_duplex_drift_config(
    simllm_sched_coll_duplex_drift_config* out_cfg);

void simllm_sched_coll_balanced_duplex_drift_config(
    simllm_sched_coll_duplex_drift_config* out_cfg);

int simllm_sched_coll_simulate_op(
    const simllm_sched_coll_hw_config* cfg,
    uint32_t mode,
    uint32_t rows,
    simllm_sched_coll_op_result* out_result);

int simllm_sched_coll_simulate_duplex_op(
    const simllm_sched_coll_hw_config* cfg,
    const simllm_sched_coll_duplex_drift_config* duplex_cfg,
    uint32_t mode,
    uint32_t rows,
    simllm_sched_coll_op_result* out_result);

int simllm_sched_rx_mux_simulate(
    const simllm_sched_coll_hw_config* cfg,
    uint64_t pipe_a_frames,
    uint64_t pipe_b_frames,
    uint32_t disjoint_peer_banks,
    simllm_sched_rx_mux_result* out_result);

int simllm_sched_stage_overlap_simulate(
    const simllm_sched_stage_overlap_config* cfg,
    const simllm_sched_stage_desc* stages,
    size_t stage_count,
    simllm_sched_stage_overlap_result* out_result);

int simllm_sched_selective_stage_overlap_simulate(
    const simllm_sched_selective_stage_overlap_config* cfg,
    const simllm_sched_selective_stage_desc* stages,
    size_t stage_count,
    simllm_sched_selective_stage_overlap_result* out_result);

enum {
    SIMLLM_DUAL_EP_POLICY_SOFT_CAP_1TO4 = 0,
    SIMLLM_DUAL_EP_POLICY_BOUNDED_CAPACITY = 1
};

typedef struct simllm_dual_ep_bridge_config {
    uint32_t version;
    uint32_t policy;
    uint32_t line_bytes;
    uint32_t burst_lines;
    uint32_t src_open_bursts;
    uint32_t rob_lines;
    uint32_t ordq_bursts;
    uint32_t rreq_fifo_entries[2];
    uint32_t cpl_payload_lines[2];
    uint32_t soft_ep0_lines;
    uint32_t imbalanced_weight[2];
    uint32_t imbalanced_policy_lines;
    uint32_t bounded_ep_caps[2];
    uint32_t bounded_weight[2];
    uint32_t bounded_policy_lines;
    uint32_t rtt_cycles;
    uint32_t completion_duty_num;
    uint32_t completion_duty_den;
    uint32_t shared_return_lines_per_clk;
    uint32_t source_ring_rows;
} simllm_dual_ep_bridge_config;

typedef struct simllm_dual_ep_bridge_result {
    uint64_t elapsed_cycles;
    uint64_t first_row_ready_cycle;
    uint64_t last_row_ready_cycle;
    uint64_t sustained_milli_bpc;
    uint64_t analytical_milli_bpc;
    uint64_t retired_lines;
    uint32_t max_rreq_fifo_bursts[2];
    uint32_t max_cpl_inflight_lines[2];
} simllm_dual_ep_bridge_result;

int simllm_sched_l7_nullnet_collective(
    const simllm_sched_coll_hw_config* cfg,
    uint32_t mode,
    uint64_t payload_bytes_per_rank,
    simllm_sched_l7_nullnet_result* out_result);

void simllm_dual_ep_bridge_default_config(
    simllm_dual_ep_bridge_config* out_cfg);

int simllm_dual_ep_bridge_simulate(
    const simllm_dual_ep_bridge_config* cfg,
    uint32_t total_rows,
    simllm_dual_ep_bridge_result* out_result);

#ifdef __cplusplus
}  /* extern "C" */

#include <cstdint>
#include <vector>

namespace simllm::rnic {

simllm_sched_coll_hw_config defaultScheduledCollectiveHwConfig() noexcept;

simllm_sched_coll_duplex_drift_config defaultDuplexDriftConfig() noexcept;

simllm_sched_coll_duplex_drift_config balancedDuplexDriftConfig() noexcept;

simllm_dual_ep_bridge_config defaultDualEpBridgeConfig() noexcept;

simllm_dual_ep_bridge_result simulateDualEpHostBridge(
    const simllm_dual_ep_bridge_config& cfg,
    std::uint32_t total_rows);

simllm_sched_coll_op_result simulateScheduledCollectiveOp(
    const simllm_sched_coll_hw_config& cfg,
    std::uint32_t mode,
    std::uint32_t rows);

simllm_sched_coll_op_result simulateDuplexScheduledCollectiveOp(
    const simllm_sched_coll_hw_config& cfg,
    const simllm_sched_coll_duplex_drift_config& duplex_cfg,
    std::uint32_t mode,
    std::uint32_t rows);

simllm_sched_rx_mux_result simulateDualPipeRxMux(
    const simllm_sched_coll_hw_config& cfg,
    std::uint64_t pipe_a_frames,
    std::uint64_t pipe_b_frames,
    bool disjoint_peer_banks = true);

simllm_sched_stage_overlap_result simulateStageResequencedSchedule(
    const simllm_sched_stage_overlap_config& cfg,
    const std::vector<simllm_sched_stage_desc>& stages);

simllm_sched_selective_stage_overlap_result simulateSelectiveStageResequencedSchedule(
    const simllm_sched_selective_stage_overlap_config& cfg,
    const std::vector<simllm_sched_selective_stage_desc>& stages);

simllm_sched_l7_nullnet_result simulateL7PacketizedNullNetwork(
    const simllm_sched_coll_hw_config& cfg,
    std::uint32_t mode,
    std::uint64_t payload_bytes_per_rank);

}  // namespace simllm::rnic
#endif  /* __cplusplus */

#endif  /* SIMLLM_RNIC_SCHEDULED_COLLECTIVE_CMODEL_H */
