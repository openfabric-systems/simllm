#include "simllm/rnic/scheduled_collective_cmodel.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

class TestRunner {
public:
    void check(bool condition, const std::string& message) {
        if (!condition) {
            ++failures_;
            std::cerr << "FAIL: " << message << '\n';
        }
    }

    std::size_t failures() const noexcept { return failures_; }

private:
    std::size_t failures_{0};
};

struct CycleGoldenCase {
    std::uint32_t dual_ep;
    std::uint32_t mode;
    std::uint32_t rows;
    std::uint64_t expected_tb_cal_cycles;
    std::uint64_t expected_dma_cycles;
};

/* 32 cycle-level RTL simulation golden cases (166.67 MHz core, 250 MHz PCIe). */
constexpr std::array<CycleGoldenCase, 32> kCycleGoldenCases{{
    {0U, 1U, 8U,   2765ULL,  1205ULL},
    {0U, 2U, 8U,   4170ULL,  1745ULL},
    {0U, 0U, 8U,   6210ULL,  4494ULL},
    {0U, 3U, 8U,   5378ULL,  3780ULL},
    {1U, 1U, 8U,   2383ULL,  1000ULL},
    {1U, 2U, 8U,   3114ULL,  1248ULL},
    {1U, 0U, 8U,   5362ULL,  3943ULL},
    {1U, 3U, 8U,   4326ULL,  2895ULL},
    {0U, 1U, 136U, 6909ULL,  5349ULL},
    {0U, 2U, 136U, 20554ULL, 18129ULL},
    {0U, 0U, 136U, 23234ULL, 21518ULL},
    {0U, 3U, 136U, 21954ULL, 20356ULL},
    {1U, 1U, 136U, 4511ULL,  3176ULL},
    {1U, 2U, 136U, 11818ULL, 9952ULL},
    {1U, 0U, 136U, 20594ULL, 19175ULL},
    {1U, 3U, 136U, 12838ULL, 11407ULL},
    {0U, 1U, 168U, 7945ULL,  6385ULL},
    {0U, 2U, 168U, 24650ULL, 22225ULL},
    {0U, 0U, 168U, 27490ULL, 25774ULL},
    {0U, 3U, 168U, 26098ULL, 24500ULL},
    {1U, 1U, 168U, 5043ULL,  3720ULL},
    {1U, 2U, 168U, 13994ULL, 12128ULL},
    {1U, 0U, 168U, 24402ULL, 22983ULL},
    {1U, 3U, 168U, 14966ULL, 13535ULL},
    {0U, 1U, 256U, 10794ULL, 9234ULL},
    {0U, 2U, 256U, 35914ULL, 33489ULL},
    {0U, 0U, 256U, 39194ULL, 37479ULL},
    {0U, 3U, 256U, 37494ULL, 35896ULL},
    {1U, 1U, 256U, 6506ULL,  5216ULL},
    {1U, 2U, 256U, 19978ULL, 18113ULL},
    {1U, 0U, 256U, 34874ULL, 33454ULL},
    {1U, 3U, 256U, 20818ULL, 19387ULL},
}};

void testCycleParityAcrossAll32Cases(TestRunner& tr) {
    for (const CycleGoldenCase& tc : kCycleGoldenCases) {
        simllm_sched_coll_hw_config cfg{};
        simllm_sched_coll_default_hw_config(&cfg);
        cfg.dual_pcie_endpoints = tc.dual_ep;
        cfg.wire_flight_cycles = 32ULL;

        simllm_sched_coll_op_result res{};
        const int rc = simllm_sched_coll_simulate_op(&cfg, tc.mode, tc.rows, &res);
        tr.check(rc == SIMLLM_SCHED_COLL_OK, "simulate_op succeeded");
        tr.check(
            res.tb_calendar_cycles == tc.expected_tb_cal_cycles,
            "exact 0-cycle calendar parity for mode=" + std::to_string(tc.mode)
                + " dual=" + std::to_string(tc.dual_ep)
                + " rows=" + std::to_string(tc.rows));

        const std::uint64_t diff =
            res.dma_completion_cycles >= tc.expected_dma_cycles
                ? (res.dma_completion_cycles - tc.expected_dma_cycles)
                : (tc.expected_dma_cycles - res.dma_completion_cycles);
        /* Require < 0.5% cycle error (<= 5000 ppm) across all 32 cases. */
        tr.check(
            diff * 1000ULL < tc.expected_dma_cycles * 5ULL,
            "DMA cycle error < 0.5% for mode=" + std::to_string(tc.mode)
                + " dual=" + std::to_string(tc.dual_ep)
                + " rows=" + std::to_string(tc.rows)
                + " got=" + std::to_string(res.dma_completion_cycles)
                + " ref=" + std::to_string(tc.expected_dma_cycles));

        if (tc.dual_ep == 1U) {
            tr.check(res.ep0_stamps == 1U && res.ep1_stamps == 1U, "dual stamps");
            tr.check(res.ep0_write_lines == res.ep1_write_lines, "balanced bit-8 striping");
        } else {
            tr.check(res.ep0_stamps == 1U && res.ep1_stamps == 0U, "single stamp");
            tr.check(res.ep1_write_lines == 0ULL, "EP1 idle in single-EP mode");
        }
        tr.check(res.tail_amplification_ppm == 1'000'000U, "zero tail amplification");
        tr.check(
            res.peak_switch_backlog_bytes <= cfg.port_buffer_bytes,
            "switch backlog bounded by port window");
    }
}

void testDualPipeRxMux(TestRunner& tr) {
    simllm_sched_coll_hw_config cfg{};
    simllm_sched_coll_default_hw_config(&cfg);

    simllm_sched_rx_mux_result dual_res{};
    const int rc = simllm_sched_rx_mux_simulate(&cfg, 14ULL, 14ULL, 1U, &dual_res);
    tr.check(rc == SIMLLM_SCHED_COLL_OK, "dual RX mux succeeded");
    tr.check(dual_res.elapsed_cycles == 238ULL, "14+14 frames drain in 238 cycles");
    tr.check(dual_res.placed_payload_beats == 448ULL, "28 * 16 = 448 payload beats");
    tr.check(dual_res.payload_bytes == 28672ULL, "28 KiB payload placed");
    tr.check(dual_res.bank_write_collisions == 0ULL, "zero disjoint bank collisions");
    tr.check(
        dual_res.effective_payload_gbps_milli == 20078ULL,
        "20.078 GB/s concurrent dual-pipe RX payload rate");

    cfg.rx_pipes = 1U;
    simllm_sched_rx_mux_result single_res{};
    const int rc_s = simllm_sched_rx_mux_simulate(&cfg, 14ULL, 14ULL, 1U, &single_res);
    tr.check(rc_s == SIMLLM_SCHED_COLL_OK, "single RX pipe succeeded");
    tr.check(single_res.elapsed_cycles == 476ULL, "single RX pipe takes 476 cycles");
}

void testStageResequencedSingleQueueOverlap(TestRunner& tr) {
    /* Two sub-cohorts (S = 2) across 4 stages:
     * Per sub-cohort stage compute = 100 us, collective wire = 90 us <= 100 us.
     * Sub-cohort B's 100 us compute completely hides Sub-cohort A's 90 us wire
     * at stages 0..2, leaving only the final sub-cohort's stage-3 wire exposed
     * or overlapped with local work. */
    std::vector<simllm_sched_stage_desc> stages(4);
    for (auto& st : stages) {
        st.pre_collective_compute_ps = 100'000'000ULL;
        st.overlap_local_compute_ps = 0ULL;
        st.collective_wire_ps = 90'000'000ULL;
    }

    simllm_sched_stage_overlap_config cfg{};
    cfg.version = SIMLLM_SCHED_COLL_ABI_VERSION;
    cfg.subcohort_count = 2U;
    cfg.tail_amplification_ppm = 1'000'000U;
    cfg.sm_contention_ppm = 0U;

    simllm_sched_stage_overlap_result res{};
    const int rc = simllm_sched_stage_overlap_simulate(
        &cfg, stages.data(), stages.size(), &res);
    tr.check(rc == SIMLLM_SCHED_COLL_OK, "stage overlap simulate succeeded");
    tr.check(res.total_compute_ps == 800'000'000ULL, "8 * 100 us = 800 us compute");
    tr.check(res.raw_collective_ps == 720'000'000ULL, "8 * 90 us = 720 us raw wire");
    tr.check(
        res.exposed_collective_ps == 90'000'000ULL,
        "only final sub-cohort tail wire (90 us) is exposed");
    tr.check(res.total_period_ps == 890'000'000ULL, "total period is 890 us");

    /* Conventional multi-rank collective with 1.25x tail amplification and
     * 10% SM contention degrades both compute and exposed communication. */
    simllm_sched_stage_overlap_config conv_cfg = cfg;
    conv_cfg.tail_amplification_ppm = 1'250'000U;
    conv_cfg.sm_contention_ppm = 100'000U;
    simllm_sched_stage_overlap_result conv_res{};
    const int rc2 = simllm_sched_stage_overlap_simulate(
        &conv_cfg, stages.data(), stages.size(), &conv_res);
    tr.check(rc2 == SIMLLM_SCHED_COLL_OK, "conventional overlap succeeded");
    tr.check(
        conv_res.total_period_ps > res.total_period_ps,
        "tail amplification + SM contention increases total period");
}

void testL7NullNetHigherRankScalingAndValidation(TestRunner& tr) {
    for (std::uint32_t ranks : {8U, 16U, 32U, 64U}) {
        simllm_sched_coll_hw_config cfg{};
        simllm_sched_coll_default_hw_config(&cfg);
        cfg.rank_count = ranks;
        simllm_sched_l7_nullnet_result r{};
        const int rc = simllm_sched_l7_nullnet_collective(
            &cfg, SIMLLM_SCHED_COLL_OWNER_REDUCE, 524'288ULL, &r);
        tr.check(rc == SIMLLM_SCHED_COLL_OK, "L7 null-net succeeded for ranks=" + std::to_string(ranks));
        tr.check(r.zero_drop_guaranteed == 1U, "pacing window fits switch buffer");
        tr.check(r.tail_amplification_ppm == 1'000'000U, "zero tail amplification");
        tr.check(r.completion_ps > r.propagation_ps, "positive completion time");
    }

    /* Fail-closed validation checks. */
    simllm_sched_coll_hw_config bad_cfg{};
    simllm_sched_coll_default_hw_config(&bad_cfg);
    simllm_sched_coll_op_result out{};
    tr.check(
        simllm_sched_coll_simulate_op(nullptr, 0U, 8U, &out) == SIMLLM_SCHED_COLL_ERR_ARG,
        "reject null config");
    tr.check(
        simllm_sched_coll_simulate_op(&bad_cfg, 9U, 8U, &out) == SIMLLM_SCHED_COLL_ERR_ARG,
        "reject invalid collective mode");
    tr.check(
        simllm_sched_coll_simulate_op(&bad_cfg, 1U, 13U, &out) == SIMLLM_SCHED_COLL_ERR_ARG,
        "reject unaligned row count");
    bad_cfg.rank_count = 6U;
    tr.check(
        simllm_sched_coll_simulate_op(&bad_cfg, 1U, 16U, &out) == SIMLLM_SCHED_COLL_ERR_ARG,
        "reject non-power-of-two rank count");
}

void testDuplexBarServiceCurveAndOscillatorDrift(TestRunner& tr) {
    simllm_sched_coll_hw_config cfg{};
    simllm_sched_coll_default_hw_config(&cfg);
    cfg.dual_pcie_endpoints = 1U;

    simllm_sched_coll_duplex_drift_config dcfg{};
    simllm_sched_coll_default_duplex_drift_config(&dcfg);
    dcfg.flight_ns = 1500ULL;
    dcfg.guard_ns = 1200ULL;

    /* At R = 256, 159-op owner-sharded trunk (40 * Mode1 + 79 * Mode2 + 1 * Mode0 + 39 * Mode3)
     * equals exactly 34,734,168,000 ps (34.734168 ms). */
    simllm_sched_coll_op_result r0{}, r1{}, r2{}, r3{};
    tr.check(
        simllm_sched_coll_simulate_duplex_op(&cfg, &dcfg, 0U, 256U, &r0) == SIMLLM_SCHED_COLL_OK,
        "duplex mode 0 R=256 succeeded");
    tr.check(
        simllm_sched_coll_simulate_duplex_op(&cfg, &dcfg, 1U, 256U, &r1) == SIMLLM_SCHED_COLL_OK,
        "duplex mode 1 R=256 succeeded");
    tr.check(
        simllm_sched_coll_simulate_duplex_op(&cfg, &dcfg, 2U, 256U, &r2) == SIMLLM_SCHED_COLL_OK,
        "duplex mode 2 R=256 succeeded");
    tr.check(
        simllm_sched_coll_simulate_duplex_op(&cfg, &dcfg, 3U, 256U, &r3) == SIMLLM_SCHED_COLL_OK,
        "duplex mode 3 R=256 succeeded");

    const std::uint64_t trunk_256_ps =
        40ULL * r1.calendar_interval_ps
        + 79ULL * r2.calendar_interval_ps
        + 1ULL * r0.calendar_interval_ps
        + 39ULL * r3.calendar_interval_ps;
    tr.check(
        trunk_256_ps == 34'734'168'000ULL,
        "exact 34.734168 ms 159-op duplex trunk at R=256 got=" + std::to_string(trunk_256_ps));

    /* Mode 1 overflow (> 32 source rows -> rows > 128) stretches slot_cycles above 21. */
    simllm_sched_coll_op_result r1_small{};
    tr.check(
        simllm_sched_coll_simulate_duplex_op(&cfg, &dcfg, 1U, 80U, &r1_small) == SIMLLM_SCHED_COLL_OK,
        "duplex mode 1 R=80 succeeded");
    tr.check(r1_small.slot_cycles == 21ULL, "R=80 fits inside 32-row read ring (slot=21)");
    tr.check(r1.slot_cycles > 21ULL, "R=256 overflows 32-row read ring (slot stretched)");

    /* Row-scaled shorter session horizon (42.7M cycles vs 150M cycles at R=8) reduces
     * multi-oscillator drift reservation monotonically. */
    simllm_sched_coll_op_result r8_flat{}, r8_scaled{};
    tr.check(
        simllm_sched_coll_simulate_duplex_op(&cfg, &dcfg, 3U, 8U, &r8_flat) == SIMLLM_SCHED_COLL_OK,
        "duplex mode 3 R=8 flat horizon succeeded");
    simllm_sched_coll_duplex_drift_config scaled_dcfg = dcfg;
    scaled_dcfg.session_horizon_cycles = 42'700'000ULL;
    tr.check(
        simllm_sched_coll_simulate_duplex_op(&cfg, &scaled_dcfg, 3U, 8U, &r8_scaled) == SIMLLM_SCHED_COLL_OK,
        "duplex mode 3 R=8 row-scaled horizon succeeded");
    tr.check(
        r8_scaled.calendar_interval_ps < r8_flat.calendar_interval_ps,
        "row-scaled session horizon reduces clock-drift reservation");

    /* Balanced dual-endpoint BAR read preset eliminates 32-row Mode-1 overflow at R=256. */
    simllm_sched_coll_duplex_drift_config bal_dcfg{};
    simllm_sched_coll_balanced_duplex_drift_config(&bal_dcfg);
    simllm_sched_coll_op_result r1_bal{};
    tr.check(
        simllm_sched_coll_simulate_duplex_op(&cfg, &bal_dcfg, 1U, 256U, &r1_bal) == SIMLLM_SCHED_COLL_OK,
        "balanced duplex mode 1 R=256 succeeded");
    tr.check(
        r1_bal.slot_cycles == 21ULL && r1_bal.calendar_interval_ps < r1.calendar_interval_ps,
        "64-row balanced read ring eliminates Mode-1 R=256 slot stretch");
}

void testSelectiveSubcohortPingPongAndUnifiedExpertOverlap(TestRunner& tr) {
    /* 40-layer hybrid pipeline:
     *   - Attention/recurrent stage splits into S=2 sub-cohorts (2 ops each -> 4 ops/layer)
     *   - Routed expert stage merges into S=1 unified pass (1 op/layer, 0 weight duplication,
     *     hiding combine wire under shared-expert + next-layer local compute)
     *   - Post-expert hyper-connection stage splits into S=2 sub-cohorts on layers 1..39 (2 ops/layer)
     * Total collective ops = 40*4 + 40*1 + 39*2 = 278 <= 512 reserve table entries. */
    std::vector<simllm_sched_selective_stage_desc> stages;
    stages.reserve(40U * 3U);
    for (std::uint32_t layer = 0; layer < 40U; ++layer) {
        stages.push_back(simllm_sched_selective_stage_desc{
            2U, 2U, 220'000'000ULL, 115'000'000ULL, 110'000'000ULL});
        stages.push_back(simllm_sched_selective_stage_desc{
            1U, 1U, 240'000'000ULL, 95'000'000ULL, 90'000'000ULL});
        if (layer + 1U < 40U) {
            stages.push_back(simllm_sched_selective_stage_desc{
                2U, 1U, 25'000'000ULL, 25'000'000ULL, 45'000'000ULL});
        }
    }

    simllm_sched_selective_stage_overlap_config cfg{};
    cfg.version = SIMLLM_SCHED_COLL_ABI_VERSION;
    cfg.max_subcohorts = 2U;
    cfg.reserve_table_capacity = 512U;
    cfg.tail_amplification_ppm = 1'000'000U;
    cfg.sm_contention_ppm = 0U;

    simllm_sched_selective_stage_overlap_result res{};
    const int rc = simllm_sched_selective_stage_overlap_simulate(
        &cfg, stages.data(), stages.size(), &res);
    tr.check(rc == SIMLLM_SCHED_COLL_OK, "selective stage overlap succeeded");
    tr.check(res.total_collective_ops == 278U, "238 + 40 = 278 collective ops");
    tr.check(res.fits_reserve_table == 1U, "278 ops fit inside 512-entry calendar");
    tr.check(
        res.exposed_collective_ps < 1'000'000'000ULL,
        "full 4-stripe coverage keeps exposed wire below 1.0 ms");

    cfg.reserve_table_capacity = 256U;
    simllm_sched_selective_stage_overlap_result res256{};
    tr.check(
        simllm_sched_selective_stage_overlap_simulate(
            &cfg, stages.data(), stages.size(), &res256) == SIMLLM_SCHED_COLL_OK,
        "256-entry table check succeeded");
    tr.check(res256.fits_reserve_table == 0U, "278 ops exceed 256-entry table");
}

void testDualEpHostBridgeFiveStageCycleModel(TestRunner& tr) {
    simllm_dual_ep_bridge_config cfg{};
    simllm_dual_ep_bridge_default_config(&cfg);
    cfg.source_ring_rows = 256U;

    simllm_dual_ep_bridge_result r_imbal{};
    tr.check(
        simllm_dual_ep_bridge_simulate(&cfg, 256U, &r_imbal) == SIMLLM_SCHED_COLL_OK,
        "1:4 soft-cap dual-EP host bridge simulation succeeded");
    tr.check(
        r_imbal.analytical_milli_bpc == 29'700ULL,
        "exact 29.70 B/clk closed-form rate at T=400, duty=99/128");
    tr.check(
        r_imbal.sustained_milli_bpc >= 29'500ULL && r_imbal.sustained_milli_bpc <= 29'900ULL,
        "5-stage cycle model converges to 29.70 B/clk got="
            + std::to_string(r_imbal.sustained_milli_bpc));
    tr.check(
        r_imbal.max_rreq_fifo_bursts[1] > 0U,
        "1:4 soft-cap policy oversubscribes EP1 request FIFO");

    simllm_dual_ep_bridge_config cap_cfg = cfg;
    cap_cfg.policy = SIMLLM_DUAL_EP_POLICY_BOUNDED_CAPACITY;
    cap_cfg.completion_duty_num = 128U;
    cap_cfg.completion_duty_den = 128U;

    simllm_dual_ep_bridge_result r_cap{};
    tr.check(
        simllm_dual_ep_bridge_simulate(&cap_cfg, 256U, &r_cap) == SIMLLM_SCHED_COLL_OK,
        "9:16 bounded-capacity dual-EP host bridge simulation succeeded");
    tr.check(
        r_cap.analytical_milli_bpc == 48'000ULL,
        "exact 48.00 B/clk closed-form rate at T=400, 300 active lines");
    tr.check(
        r_cap.sustained_milli_bpc >= 47'300ULL && r_cap.sustained_milli_bpc <= 48'200ULL,
        "9:16 bounded-capacity cycle model converges to ~47.5-48.0 B/clk");
    tr.check(
        r_cap.max_rreq_fifo_bursts[0] == 0U && r_cap.max_rreq_fifo_bursts[1] == 0U,
        "bounded-capacity room check eliminates request FIFO oversubscription");
}

}  // namespace

int main() {
    TestRunner tr;
    testCycleParityAcrossAll32Cases(tr);
    testDualPipeRxMux(tr);
    testStageResequencedSingleQueueOverlap(tr);
    testL7NullNetHigherRankScalingAndValidation(tr);
    testDuplexBarServiceCurveAndOscillatorDrift(tr);
    testSelectiveSubcohortPingPongAndUnifiedExpertOverlap(tr);
    testDualEpHostBridgeFiveStageCycleModel(tr);
    if (tr.failures() != 0U) {
        std::cerr << tr.failures() << " scheduled collective C-model test failure(s)\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
