#include "simllm/rnic/scheduled_collective_cmodel.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace simllm::rnic {
namespace {

std::uint64_t ceilDiv(std::uint64_t num, std::uint64_t den) {
    if (den == 0) {
        throw std::invalid_argument("scheduled collective divisor must be nonzero");
    }
    return num / den + (num % den != 0 ? 1ULL : 0ULL);
}

std::uint64_t checkedAdd(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw std::overflow_error("scheduled collective addition overflow");
    }
    return a + b;
}

std::uint64_t checkedMul(std::uint64_t a, std::uint64_t b) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::overflow_error("scheduled collective multiplication overflow");
    }
    return a * b;
}

void validateHwConfig(const simllm_sched_coll_hw_config& cfg) {
    if (cfg.version != SIMLLM_SCHED_COLL_ABI_VERSION) {
        throw std::invalid_argument("unsupported scheduled collective config version");
    }
    if (cfg.dual_pcie_endpoints > 1U) {
        throw std::invalid_argument("dual_pcie_endpoints must be 0 or 1");
    }
    if (cfg.rx_pipes == 0U || cfg.rx_pipes > 4U) {
        throw std::invalid_argument("rx_pipes must be between 1 and 4");
    }
    if (cfg.frame_beats < 2U) {
        throw std::invalid_argument("frame_beats must be at least 2");
    }
    if (cfg.core_clock_period_ps == 0ULL || cfg.ep_clock_period_ps == 0ULL) {
        throw std::invalid_argument("clock periods must be positive");
    }
    if (cfg.rank_count < 2U || (cfg.rank_count & (cfg.rank_count - 1U)) != 0U) {
        throw std::invalid_argument("rank_count must be a power of two >= 2");
    }
    if (cfg.lanes_per_rank == 0U || cfg.lane_rate_bps == 0ULL) {
        throw std::invalid_argument("lane geometry must be positive");
    }
    if (cfg.port_buffer_bytes < 4096ULL) {
        throw std::invalid_argument("port_buffer_bytes must be at least 4096");
    }
}

void validateDuplexDriftConfig(const simllm_sched_coll_duplex_drift_config& dcfg) {
    if (dcfg.version != SIMLLM_SCHED_COLL_ABI_VERSION) {
        throw std::invalid_argument("unsupported duplex drift config version");
    }
    if (dcfg.read_under_write_bpc == 0U || dcfg.pre_read_bpc == 0U || dcfg.mode1_overflow_bpc == 0U) {
        throw std::invalid_argument("duplex BAR read byte-per-clock rates must be positive");
    }
    if (dcfg.source_ring_bytes < 4096ULL) {
        throw std::invalid_argument("source_ring_bytes must be at least one 4 KiB row");
    }
    if (dcfg.reference_horizon_cycles == 0ULL) {
        throw std::invalid_argument("reference_horizon_cycles must be positive");
    }
}

}  // namespace

simllm_sched_coll_hw_config defaultScheduledCollectiveHwConfig() noexcept {
    simllm_sched_coll_hw_config cfg{};
    cfg.version = SIMLLM_SCHED_COLL_ABI_VERSION;
    cfg.dual_pcie_endpoints = 1U;
    cfg.rx_pipes = 2U;
    cfg.frame_beats = 17U;
    cfg.core_clock_period_ps = 6000ULL;
    cfg.ep_clock_period_ps = 4000ULL;
    cfg.calendar_flight_cycles = 500ULL;
    cfg.wire_flight_cycles = 32ULL;
    cfg.rank_count = 8U;
    cfg.lanes_per_rank = 4U;
    cfg.lane_rate_bps = 25'000'000'000ULL;
    cfg.port_buffer_bytes = 262'144ULL;
    return cfg;
}

simllm_sched_coll_duplex_drift_config defaultDuplexDriftConfig() noexcept {
    simllm_sched_coll_duplex_drift_config dcfg{};
    dcfg.version = SIMLLM_SCHED_COLL_ABI_VERSION;
    dcfg.read_under_write_bpc = 16U;
    dcfg.pre_read_bpc = 16U;
    dcfg.mode1_overflow_bpc = 13U;
    dcfg.source_ring_bytes = 32ULL * 4096ULL;
    dcfg.mode1_overflow_tlb_cycles = 1000ULL;
    dcfg.read_rtt_cycles = 200ULL;
    dcfg.pre_rtt_cycles = 160ULL;
    dcfg.flight_ns = 3000ULL;
    dcfg.guard_ns = 3000ULL;
    dcfg.intra_domain_drift_milli_ppm = 11'300U;
    dcfg.cross_domain_drift_milli_ppm = 14'380U;
    dcfg.session_horizon_cycles = 150'000'000ULL;
    dcfg.reference_horizon_cycles = 150'000'000ULL;
    dcfg.t0_skew_cycles = 155ULL;
    dcfg.wrfence_base_cycles[0] = 480ULL;
    dcfg.wrfence_base_cycles[1] = 960ULL;
    dcfg.wrfence_base_cycles[2] = 480ULL;
    dcfg.wrfence_base_cycles[3] = 720ULL;
    dcfg.wrfence_horizon_drift_cycles = 1600ULL;
    dcfg.gmmu_pte_lead_ps = 18'000'000ULL;
    return dcfg;
}

simllm_sched_coll_duplex_drift_config balancedDuplexDriftConfig() noexcept {
    simllm_sched_coll_duplex_drift_config dcfg = defaultDuplexDriftConfig();
    dcfg.read_under_write_bpc = 36U;
    dcfg.pre_read_bpc = 52U;
    dcfg.mode1_overflow_bpc = 36U;
    dcfg.source_ring_bytes = 64ULL * 4096ULL;
    dcfg.mode1_overflow_tlb_cycles = 0ULL;
    dcfg.read_rtt_cycles = 140ULL;
    dcfg.pre_rtt_cycles = 120ULL;
    dcfg.flight_ns = 1200ULL;
    dcfg.guard_ns = 900ULL;
    dcfg.session_horizon_cycles = 120'000'000ULL;
    dcfg.t0_skew_cycles = 120ULL;
    dcfg.wrfence_base_cycles[0] = 320ULL;
    dcfg.wrfence_base_cycles[1] = 520ULL;
    dcfg.wrfence_base_cycles[2] = 320ULL;
    dcfg.wrfence_base_cycles[3] = 440ULL;
    dcfg.wrfence_horizon_drift_cycles = 900ULL;
    dcfg.gmmu_pte_lead_ps = 2'000'000ULL;
    return dcfg;
}

simllm_sched_coll_op_result simulateScheduledCollectiveOp(
    const simllm_sched_coll_hw_config& cfg,
    std::uint32_t mode,
    std::uint32_t rows) {
    validateHwConfig(cfg);
    if (mode > SIMLLM_SCHED_COLL_OWNER_REDUCE) {
        throw std::invalid_argument("invalid scheduled collective mode");
    }
    if (rows < cfg.rank_count || rows > 1024U) {
        throw std::invalid_argument("rows out of supported collective range");
    }
    const std::uint32_t row_quantum =
        (mode == SIMLLM_SCHED_COLL_FULL_ALLREDUCE) ? 4U : cfg.rank_count;
    if ((rows % row_quantum) != 0U || (rows % 8U) != 0U) {
        throw std::invalid_argument("rows must align to collective group quantum");
    }

    const bool dual = (cfg.dual_pcie_endpoints == 1U);
    const std::uint64_t bpc = dual ? 64ULL : 32ULL;
    const std::uint64_t peers = static_cast<std::uint64_t>(cfg.rank_count - 1U);

    std::uint64_t slots = 0;
    std::uint64_t in_b = 0;
    std::uint64_t out_b = 0;
    switch (mode) {
    case SIMLLM_SCHED_COLL_FULL_ALLREDUCE:
        slots = 4ULL * peers;
        in_b = 16384ULL;
        out_b = 16384ULL;
        break;
    case SIMLLM_SCHED_COLL_GROUP_TRANSPOSE:
        slots = peers;
        in_b = 8192ULL;
        out_b = 8192ULL;
        break;
    case SIMLLM_SCHED_COLL_OWNER_MULTICAST:
        slots = 4ULL * static_cast<std::uint64_t>(cfg.rank_count);
        in_b = 4096ULL;
        out_b = 4096ULL * static_cast<std::uint64_t>(cfg.rank_count);
        break;
    case SIMLLM_SCHED_COLL_OWNER_REDUCE:
        slots = 4ULL * peers;
        in_b = 4096ULL * static_cast<std::uint64_t>(cfg.rank_count);
        out_b = 4096ULL;
        break;
    default:
        throw std::invalid_argument("invalid scheduled collective mode");
    }

    const std::uint64_t groups = static_cast<std::uint64_t>(rows / row_quantum);
    const std::uint64_t max_io_b = std::max(in_b, out_b);
    const std::uint64_t min_slot_cycles = static_cast<std::uint64_t>(cfg.frame_beats);
    const std::uint64_t slot_cycles =
        std::max(min_slot_cycles, ceilDiv(max_io_b, checkedMul(slots, bpc)));
    const std::uint64_t group_cycles = checkedMul(slots, slot_cycles);

    std::uint64_t phase_a = 0;
    std::uint64_t phase_b = 0;
    if (mode == SIMLLM_SCHED_COLL_FULL_ALLREDUCE) {
        phase_a = ceilDiv(checkedAdd(cfg.calendar_flight_cycles, 160ULL), group_cycles);
        phase_b = phase_a;
    } else if (mode == SIMLLM_SCHED_COLL_OWNER_REDUCE) {
        phase_a = ceilDiv(checkedAdd(cfg.calendar_flight_cycles, 480ULL), group_cycles);
        phase_b = 0;
    }

    const std::uint64_t lead_cycles =
        checkedAdd(cfg.calendar_flight_cycles, ceilDiv(in_b, bpc));
    const std::uint64_t drain_extra =
        (mode == SIMLLM_SCHED_COLL_OWNER_REDUCE) ? 160ULL : 0ULL;
    const std::uint64_t drain_cycles =
        checkedAdd(checkedAdd(1500ULL, ceilDiv(out_b, bpc)), drain_extra);
    const std::uint64_t active_phases =
        checkedAdd(checkedAdd(groups - 1ULL, phase_a), phase_b);
    const std::uint64_t span_cycles =
        checkedAdd(checkedAdd(checkedMul(active_phases, group_cycles), group_cycles),
                   drain_cycles);

    const std::uint64_t calendar_interval_cycles =
        checkedAdd(checkedAdd(lead_cycles, span_cycles), 2ULL);
    const std::uint64_t tb_calendar_cycles =
        checkedAdd(lead_cycles, span_cycles) >= 6ULL
            ? (checkedAdd(lead_cycles, span_cycles) - 6ULL)
            : 0ULL;
    const std::uint64_t start_rel_cycles =
        lead_cycles >= 6ULL ? (lead_cycles - 6ULL) : 0ULL;

    /*
     * Cycle-level burst pipeline simulation:
     *   1. Packet slots arrive through the 2x512b RX mux (frame_beats clocks)
     *      after wire_flight_cycles.
     *   2. Four-chunk round-robin tree-fold (40 clocks per 1024 B chunk) or
     *      sliding raw ring (256-chunk ring) publishes 256 B (4 x 64 B) bursts.
     *   3. Host AXI -> PCIe bridge drains 256 B bursts (4 data clocks + 1/4
     *      burst publish handshake = 4.25 core clocks/burst when posted write
     *      buffer absorbs bursts), striping even/odd 256 B blocks across
     *      EP0 (addr[8]==0) and EP1 (addr[8]==1) when dual_pcie_endpoints==1.
     *   4. Ordered completion stamps (1 on EP0 in single-EP mode; 2 ordered
     *      stamps across EP0 +128B and EP1 +384B in dual-EP mode) close the op.
     */
    const std::uint64_t clk_ps = cfg.core_clock_period_ps;
    const std::uint64_t burst_service_ps = (checkedMul(clk_ps, 17ULL)) / 4ULL;
    const std::uint64_t rx_frame_clks = static_cast<std::uint64_t>(cfg.frame_beats);
    const std::uint64_t pipe_clks = 8ULL;
    const std::uint64_t chunk_fold_clks = 40ULL;

    std::uint64_t dma_busy_ps = 0ULL;
    std::uint64_t total_bursts = 0ULL;

    for (std::uint64_t g = 0; g < groups; ++g) {
        if (mode == SIMLLM_SCHED_COLL_FULL_ALLREDUCE) {
            const std::uint64_t p_start =
                checkedAdd(start_rel_cycles, checkedMul(g + phase_a + phase_b, group_cycles));
            for (std::uint64_t ch = 0; ch < 4ULL; ++ch) {
                const std::uint64_t ch_ready =
                    p_start + (slots - 4ULL + ch) * slot_cycles
                    + cfg.wire_flight_cycles + rx_frame_clks + pipe_clks;
                for (std::uint64_t bi = 0; bi < 16ULL; ++bi) {
                    const std::uint64_t arr_ps =
                        checkedMul(ch_ready + ch * 64ULL + bi * 4ULL, clk_ps);
                    dma_busy_ps = std::max(dma_busy_ps, arr_ps) + burst_service_ps;
                    ++total_bursts;
                }
            }
        } else if (mode == SIMLLM_SCHED_COLL_OWNER_REDUCE) {
            const std::uint64_t p_start =
                checkedAdd(start_rel_cycles, checkedMul(g + phase_a, group_cycles));
            std::uint64_t fold_free_c = 0ULL;
            for (std::uint64_t ch = 0; ch < 4ULL; ++ch) {
                /* Local owner chunk pre-fold (40 clks + 2 mux clks) precedes peer tree fold. */
                const std::uint64_t rx_done =
                    p_start + (slots - 4ULL + ch) * slot_cycles
                    + cfg.wire_flight_cycles + rx_frame_clks + pipe_clks + 99ULL;
                const std::uint64_t fold_done =
                    std::max(fold_free_c, rx_done) + chunk_fold_clks;
                fold_free_c = fold_done;
                for (std::uint64_t bi = 0; bi < 4ULL; ++bi) {
                    const std::uint64_t arr_ps =
                        checkedMul(fold_done + bi * 4ULL, clk_ps);
                    dma_busy_ps = std::max(dma_busy_ps, arr_ps) + burst_service_ps;
                    ++total_bursts;
                }
            }
        } else if (mode == SIMLLM_SCHED_COLL_GROUP_TRANSPOSE) {
            const std::uint64_t p_start =
                checkedAdd(start_rel_cycles, checkedMul(g, group_cycles));
            const std::uint64_t ready_c =
                p_start + (slots - 1ULL) * slot_cycles
                + cfg.wire_flight_cycles + rx_frame_clks + pipe_clks + 38ULL;
            const std::uint64_t bursts_per_grp = out_b / 256ULL;
            for (std::uint64_t bi = 0; bi < bursts_per_grp; ++bi) {
                const std::uint64_t arr_ps = checkedMul(ready_c + bi * 4ULL, clk_ps);
                dma_busy_ps = std::max(dma_busy_ps, arr_ps) + burst_service_ps;
                ++total_bursts;
            }
        } else {
            /* SIMLLM_SCHED_COLL_OWNER_MULTICAST */
            const std::uint64_t p_start =
                checkedAdd(start_rel_cycles, checkedMul(g, group_cycles));
            for (std::uint64_t sl = 0; sl < slots; ++sl) {
                const std::uint64_t ready_c =
                    p_start + sl * slot_cycles
                    + cfg.wire_flight_cycles + rx_frame_clks + pipe_clks + 53ULL;
                for (std::uint64_t bi = 0; bi < 4ULL; ++bi) {
                    const std::uint64_t arr_ps = checkedMul(ready_c + bi * 4ULL, clk_ps);
                    dma_busy_ps = std::max(dma_busy_ps, arr_ps) + burst_service_ps;
                    ++total_bursts;
                }
            }
        }
    }

    const std::uint64_t stamp_cycles = dual ? 34ULL : 6ULL;
    const std::uint64_t dma_completion_ps =
        checkedAdd(dma_busy_ps, checkedMul(stamp_cycles, clk_ps));
    const std::uint64_t dma_completion_cycles =
        (dma_completion_ps + clk_ps / 2ULL) / clk_ps;

    const std::uint64_t payload_lines = total_bursts * 4ULL;
    std::uint64_t ep0_lines = 0ULL;
    std::uint64_t ep1_lines = 0ULL;
    if (dual) {
        const std::uint64_t even_bursts = (total_bursts + 1ULL) / 2ULL;
        const std::uint64_t odd_bursts = total_bursts / 2ULL;
        ep0_lines = even_bursts * 4ULL + 1ULL;
        ep1_lines = odd_bursts * 4ULL + 1ULL;
    } else {
        ep0_lines = payload_lines + 1ULL;
        ep1_lines = 0ULL;
    }

    const std::uint64_t tx_frames_per_group =
        (mode == SIMLLM_SCHED_COLL_FULL_ALLREDUCE) ? (2ULL * slots) : slots;
    const std::uint64_t peak_backlog_bytes =
        std::min(cfg.port_buffer_bytes, checkedMul(slots, 1088ULL));

    simllm_sched_coll_op_result res{};
    res.groups = groups;
    res.slots_per_group = slots;
    res.slot_cycles = slot_cycles;
    res.group_cycles = group_cycles;
    res.lead_cycles = lead_cycles;
    res.drain_cycles = drain_cycles;
    res.span_cycles = span_cycles;
    res.calendar_interval_cycles = calendar_interval_cycles;
    res.tb_calendar_cycles = tb_calendar_cycles;
    res.dma_completion_cycles = dma_completion_cycles;
    res.calendar_interval_ps = checkedMul(calendar_interval_cycles, clk_ps);
    res.dma_completion_ps = dma_completion_ps;
    res.input_bytes_per_rank = checkedMul(groups, in_b);
    res.output_bytes_per_rank = checkedMul(groups, out_b);
    res.wire_frames_tx_per_rank = checkedMul(groups, tx_frames_per_group);
    res.ep0_write_lines = ep0_lines;
    res.ep1_write_lines = ep1_lines;
    res.ep0_stamps = 1U;
    res.ep1_stamps = dual ? 1U : 0U;
    res.peak_switch_backlog_bytes = peak_backlog_bytes;
    res.tail_amplification_ppm = 1'000'000U;
    return res;
}

simllm_sched_coll_op_result simulateDuplexScheduledCollectiveOp(
    const simllm_sched_coll_hw_config& cfg,
    const simllm_sched_coll_duplex_drift_config& duplex_cfg,
    std::uint32_t mode,
    std::uint32_t rows) {
    validateHwConfig(cfg);
    validateDuplexDriftConfig(duplex_cfg);
    if (mode > SIMLLM_SCHED_COLL_OWNER_REDUCE) {
        throw std::invalid_argument("invalid scheduled collective mode");
    }
    if (rows < cfg.rank_count || rows > 1024U) {
        throw std::invalid_argument("rows out of supported collective range");
    }
    const std::uint32_t row_quantum =
        (mode == SIMLLM_SCHED_COLL_FULL_ALLREDUCE) ? 4U : cfg.rank_count;
    if ((rows % row_quantum) != 0U || (rows % 8U) != 0U) {
        throw std::invalid_argument("rows must align to collective group quantum");
    }

    const bool dual = (cfg.dual_pcie_endpoints == 1U);
    const std::uint64_t bpc = dual ? 64ULL : 32ULL;
    const std::uint64_t peers = static_cast<std::uint64_t>(cfg.rank_count - 1U);
    const std::uint64_t ranks = static_cast<std::uint64_t>(cfg.rank_count);
    const std::uint64_t clk_ps = cfg.core_clock_period_ps;
    const std::uint64_t flight = ceilDiv(checkedMul(duplex_cfg.flight_ns, 1000ULL), clk_ps);
    const std::uint64_t guard =
        std::max<std::uint64_t>(1ULL, ceilDiv(checkedMul(duplex_cfg.guard_ns, 1000ULL), clk_ps));

    std::uint64_t slots = 0ULL;
    std::uint64_t in_b = 0ULL;
    std::uint64_t out_b = 0ULL;
    std::uint64_t src_rows = 0ULL;
    std::uint64_t free_slots = 0ULL;
    switch (mode) {
    case SIMLLM_SCHED_COLL_FULL_ALLREDUCE:
        slots = 4ULL * peers;
        in_b = 16384ULL;
        out_b = 16384ULL;
        src_rows = static_cast<std::uint64_t>(rows);
        free_slots = 12ULL;
        break;
    case SIMLLM_SCHED_COLL_GROUP_TRANSPOSE:
        slots = peers;
        in_b = 8192ULL;
        out_b = 8192ULL;
        src_rows = ceilDiv(static_cast<std::uint64_t>(rows), 4ULL);
        free_slots = 7ULL;
        break;
    case SIMLLM_SCHED_COLL_OWNER_MULTICAST:
        slots = 4ULL * ranks;
        in_b = 4096ULL;
        out_b = 4096ULL * ranks;
        src_rows = ceilDiv(static_cast<std::uint64_t>(rows), ranks);
        free_slots = 4ULL;
        break;
    case SIMLLM_SCHED_COLL_OWNER_REDUCE:
        slots = 4ULL * peers;
        in_b = 4096ULL * ranks;
        out_b = 4096ULL;
        src_rows = static_cast<std::uint64_t>(rows);
        free_slots = 24ULL;
        break;
    default:
        throw std::invalid_argument("invalid scheduled collective mode");
    }

    const std::uint64_t groups = static_cast<std::uint64_t>(rows / row_quantum);
    const std::uint64_t src_bytes = checkedMul(src_rows, 4096ULL);
    const std::uint64_t ring_cap = duplex_cfg.source_ring_bytes;
    const std::uint64_t fb = static_cast<std::uint64_t>(cfg.frame_beats);
    const std::uint64_t min_slot =
        (mode == SIMLLM_SCHED_COLL_GROUP_TRANSPOSE)
            ? (fb + 4ULL)
            : ((mode == SIMLLM_SCHED_COLL_OWNER_MULTICAST && rows > 64U) ? (fb + 1ULL) : fb);

    const std::uint64_t rate_bytes = dual ? out_b : std::max(in_b, out_b);
    std::uint64_t slot_cycles =
        std::max(min_slot, ceilDiv(rate_bytes, checkedMul(slots, bpc)));

    std::uint64_t need_fill = 0ULL;
    if (src_bytes > ring_cap && groups > 1ULL) {
        const std::uint64_t total_prev_slots = checkedMul(groups - 1ULL, slots);
        const std::uint64_t eff_slots =
            total_prev_slots > free_slots ? (total_prev_slots - free_slots) : 1ULL;
        const std::uint64_t over_bpc =
            (mode == SIMLLM_SCHED_COLL_GROUP_TRANSPOSE)
                ? static_cast<std::uint64_t>(duplex_cfg.mode1_overflow_bpc)
                : static_cast<std::uint64_t>(duplex_cfg.read_under_write_bpc);
        const std::uint64_t over_tlb =
            (mode == SIMLLM_SCHED_COLL_GROUP_TRANSPOSE)
                ? duplex_cfg.mode1_overflow_tlb_cycles
                : 0ULL;
        const std::uint64_t need_clks = checkedAdd(
            checkedAdd(ceilDiv(src_bytes - ring_cap, over_bpc), duplex_cfg.read_rtt_cycles),
            over_tlb);
        slot_cycles = std::max(slot_cycles, ceilDiv(need_clks, eff_slots));
        need_fill = checkedAdd(
            duplex_cfg.read_rtt_cycles,
            ceilDiv(ring_cap, static_cast<std::uint64_t>(duplex_cfg.pre_read_bpc)));
    }

    std::uint64_t group_cycles = checkedMul(slots, slot_cycles);

    /* Multi-oscillator quartz drift accumulation across session_horizon_cycles. */
    const std::uint64_t intra_drift = ceilDiv(
        checkedMul(duplex_cfg.session_horizon_cycles,
                   static_cast<std::uint64_t>(duplex_cfg.intra_domain_drift_milli_ppm)),
        1'000'000'000ULL);
    const std::uint64_t cross_drift = ceilDiv(
        checkedMul(duplex_cfg.session_horizon_cycles,
                   static_cast<std::uint64_t>(duplex_cfg.cross_domain_drift_milli_ppm)),
        1'000'000'000ULL);
    const std::uint64_t skew_m3 = checkedAdd(intra_drift, duplex_cfg.t0_skew_cycles);

    std::uint64_t phase_a = 0ULL;
    std::uint64_t phase_b = 0ULL;
    if (mode == SIMLLM_SCHED_COLL_FULL_ALLREDUCE) {
        const std::uint64_t skew_a = checkedAdd(skew_m3, 70ULL);
        const std::uint64_t skew_b =
            checkedAdd(checkedAdd(cross_drift, duplex_cfg.t0_skew_cycles), 88ULL);
        const std::uint64_t need_a = checkedAdd(checkedAdd(skew_a, flight), 320ULL);
        const std::uint64_t need_b = checkedAdd(checkedAdd(skew_b, flight), 320ULL);
        phase_a = std::max<std::uint64_t>(
            1ULL, ceilDiv(need_a > slot_cycles ? (need_a - slot_cycles) : 1ULL, group_cycles));
        phase_b = std::max<std::uint64_t>(
            1ULL, ceilDiv(need_b > slot_cycles ? (need_b - slot_cycles) : 1ULL, group_cycles));
    } else if (mode == SIMLLM_SCHED_COLL_OWNER_REDUCE) {
        const std::uint64_t need_a3 = checkedAdd(checkedAdd(skew_m3, flight), 480ULL);
        phase_a = std::min<std::uint64_t>(
            3ULL,
            std::max<std::uint64_t>(
                1ULL,
                ceilDiv(need_a3 > slot_cycles ? (need_a3 - slot_cycles) : 1ULL, group_cycles)));
        const std::uint64_t span_slots = checkedAdd(checkedMul(3ULL, slots), 1ULL);
        if (phase_a == 3ULL && checkedMul(span_slots, slot_cycles) < need_a3) {
            slot_cycles = ceilDiv(need_a3, span_slots);
            group_cycles = checkedMul(slots, slot_cycles);
        }
    }

    const std::uint64_t read_bpc =
        static_cast<std::uint64_t>(duplex_cfg.read_under_write_bpc);
    const std::uint64_t need_tick0 =
        checkedAdd(duplex_cfg.pre_rtt_cycles, ceilDiv(in_b, dual ? 48ULL : 24ULL));
    const std::uint64_t end_sub = checkedMul(groups - 1ULL, group_cycles);
    const std::uint64_t rd_all = ceilDiv(src_bytes, read_bpc);
    const std::uint64_t need_end = checkedAdd(
        duplex_cfg.read_rtt_cycles, rd_all > end_sub ? (rd_all - end_sub) : 0ULL);

    const std::uint64_t g_cap_n = std::min<std::uint64_t>(groups, ring_cap / in_b);
    std::uint64_t need_cap = 0ULL;
    if (g_cap_n > 0ULL) {
        const std::uint64_t cap_sub = checkedMul(g_cap_n - 1ULL, group_cycles);
        const std::uint64_t rd_cap = ceilDiv(checkedMul(g_cap_n, in_b), read_bpc);
        need_cap = checkedAdd(
            duplex_cfg.read_rtt_cycles, rd_cap > cap_sub ? (rd_cap - cap_sub) : 0ULL);
    }

    const std::uint64_t base_lead = checkedAdd(flight, ceilDiv(in_b, bpc));
    const std::uint64_t lead_cycles =
        std::max({base_lead, need_tick0, need_fill, need_end, need_cap});

    std::uint64_t wrfence_dual = 0ULL;
    if (dual) {
        const std::uint64_t scaled_wrfence_drift = ceilDiv(
            checkedMul(duplex_cfg.wrfence_horizon_drift_cycles,
                       duplex_cfg.session_horizon_cycles),
            duplex_cfg.reference_horizon_cycles);
        wrfence_dual = checkedAdd(duplex_cfg.wrfence_base_cycles[mode], scaled_wrfence_drift);
    }

    const std::uint64_t drain_extra =
        (mode == SIMLLM_SCHED_COLL_OWNER_REDUCE) ? 160ULL : 0ULL;
    const std::uint64_t drain_cycles = checkedAdd(
        checkedAdd(checkedAdd(checkedAdd(checkedMul(2ULL, flight), ceilDiv(out_b, bpc)),
                              wrfence_dual),
                   guard),
        drain_extra);

    const std::uint64_t active_phases =
        checkedAdd(checkedAdd(groups - 1ULL, phase_a), phase_b);
    const std::uint64_t span_cycles = checkedAdd(
        checkedAdd(checkedMul(active_phases, group_cycles), group_cycles),
        drain_cycles);
    const std::uint64_t calendar_interval_cycles =
        checkedAdd(checkedAdd(lead_cycles, span_cycles), 2ULL);

    /* Physical zero-drift burst DMA service for comparison against reservation. */
    const simllm_sched_coll_op_result base_dma =
        simulateScheduledCollectiveOp(cfg, mode, rows);

    simllm_sched_coll_op_result res = base_dma;
    res.groups = groups;
    res.slots_per_group = slots;
    res.slot_cycles = slot_cycles;
    res.group_cycles = group_cycles;
    res.lead_cycles = lead_cycles;
    res.drain_cycles = drain_cycles;
    res.span_cycles = span_cycles;
    res.calendar_interval_cycles = calendar_interval_cycles;
    res.tb_calendar_cycles =
        checkedAdd(lead_cycles, span_cycles) >= 6ULL
            ? (checkedAdd(lead_cycles, span_cycles) - 6ULL)
            : 0ULL;
    res.calendar_interval_ps = checkedMul(calendar_interval_cycles, clk_ps);
    return res;
}

simllm_sched_rx_mux_result simulateDualPipeRxMux(
    const simllm_sched_coll_hw_config& cfg,
    std::uint64_t pipe_a_frames,
    std::uint64_t pipe_b_frames,
    bool disjoint_peer_banks) {
    validateHwConfig(cfg);
    if (pipe_a_frames == 0ULL && pipe_b_frames == 0ULL) {
        throw std::invalid_argument("at least one RX pipe must receive frames");
    }
    const std::uint64_t payload_beats_per_frame =
        static_cast<std::uint64_t>(cfg.frame_beats - 1U);
    const std::uint64_t total_frames = checkedAdd(pipe_a_frames, pipe_b_frames);

    std::uint64_t elapsed_cycles = 0ULL;
    std::uint64_t collisions = 0ULL;
    if (cfg.rx_pipes == 1U) {
        elapsed_cycles = checkedMul(total_frames, cfg.frame_beats);
    } else {
        const std::uint64_t max_pipe_frames = std::max(pipe_a_frames, pipe_b_frames);
        const std::uint64_t concurrent_frames = std::min(pipe_a_frames, pipe_b_frames);
        elapsed_cycles = checkedMul(max_pipe_frames, cfg.frame_beats);
        if (!disjoint_peer_banks) {
            collisions = checkedMul(concurrent_frames, payload_beats_per_frame);
            elapsed_cycles = checkedAdd(elapsed_cycles, collisions);
        }
    }

    const std::uint64_t placed_beats =
        checkedMul(total_frames, payload_beats_per_frame);
    const std::uint64_t payload_bytes = checkedMul(placed_beats, 64ULL);
    const std::uint64_t elapsed_ps =
        checkedMul(elapsed_cycles, cfg.core_clock_period_ps);
    const std::uint64_t milli_gbps =
        elapsed_ps > 0ULL
            ? checkedMul(payload_bytes, 1'000'000ULL) / elapsed_ps
            : 0ULL;

    simllm_sched_rx_mux_result res{};
    res.elapsed_cycles = elapsed_cycles;
    res.elapsed_ps = elapsed_ps;
    res.placed_payload_beats = placed_beats;
    res.payload_bytes = payload_bytes;
    res.effective_payload_gbps_milli = milli_gbps;
    res.bank_write_collisions = collisions;
    return res;
}

simllm_sched_stage_overlap_result simulateStageResequencedSchedule(
    const simllm_sched_stage_overlap_config& cfg,
    const std::vector<simllm_sched_stage_desc>& stages) {
    if (cfg.version != SIMLLM_SCHED_COLL_ABI_VERSION) {
        throw std::invalid_argument("unsupported stage overlap config version");
    }
    if (cfg.subcohort_count == 0U || cfg.subcohort_count > 64U) {
        throw std::invalid_argument("subcohort_count must be between 1 and 64");
    }
    if (cfg.tail_amplification_ppm < 1'000'000U) {
        throw std::invalid_argument("tail_amplification_ppm must be >= 1,000,000");
    }
    if (cfg.sm_contention_ppm >= 1'000'000U) {
        throw std::invalid_argument("sm_contention_ppm must be < 1,000,000");
    }
    if (stages.empty()) {
        throw std::invalid_argument("stages must be non-empty");
    }

    const std::size_t s_cnt = static_cast<std::size_t>(cfg.subcohort_count);
    std::uint64_t gpu_cursor_ps = 0ULL;
    std::uint64_t net_cursor_ps = 0ULL;
    std::vector<std::uint64_t> subcohort_ready_ps(s_cnt, 0ULL);

    std::uint64_t total_compute_ps = 0ULL;
    std::uint64_t raw_collective_ps = 0ULL;
    std::uint64_t amplified_collective_ps = 0ULL;

    const auto scalePpm = [](std::uint64_t val, std::uint32_t ppm) -> std::uint64_t {
        return ceilDiv(checkedMul(val, static_cast<std::uint64_t>(ppm)), 1'000'000ULL);
    };

    for (const simllm_sched_stage_desc& st : stages) {
        for (std::size_t s = 0; s < s_cnt; ++s) {
            /* Stage-resequenced implicit time barrier: single GPU command queue
             * begins sub-cohort s at stage k only once BOTH the GPU queue is
             * free AND sub-cohort s's stage-(k-1) collective has finished. */
            const std::uint64_t start_ps = std::max(gpu_cursor_ps, subcohort_ready_ps[s]);

            std::uint64_t pre_ps = st.pre_collective_compute_ps;
            if (cfg.sm_contention_ppm > 0U && net_cursor_ps > start_ps) {
                const std::uint64_t overlap_span =
                    std::min(pre_ps, net_cursor_ps - start_ps);
                const std::uint64_t penalty =
                    scalePpm(overlap_span, cfg.sm_contention_ppm);
                pre_ps = checkedAdd(pre_ps, penalty);
            }
            const std::uint64_t kick_ps = checkedAdd(start_ps, pre_ps);
            total_compute_ps = checkedAdd(total_compute_ps, pre_ps);

            /* Collective transfer runs on the network/DMA engine concurrently
             * with subsequent single-queue GPU kernels (local overlap work of
             * sub-cohort s AND pre-collective compute of sub-cohorts s' != s). */
            const std::uint64_t amp_wire_ps =
                scalePpm(st.collective_wire_ps, cfg.tail_amplification_ppm);
            raw_collective_ps = checkedAdd(raw_collective_ps, st.collective_wire_ps);
            amplified_collective_ps = checkedAdd(amplified_collective_ps, amp_wire_ps);

            std::uint64_t wire_finish_ps = kick_ps;
            if (amp_wire_ps > 0ULL) {
                const std::uint64_t net_start = std::max(net_cursor_ps, kick_ps);
                wire_finish_ps = checkedAdd(net_start, amp_wire_ps);
                net_cursor_ps = wire_finish_ps;
            }

            std::uint64_t local_ps = st.overlap_local_compute_ps;
            if (cfg.sm_contention_ppm > 0U && local_ps > 0ULL && net_cursor_ps > kick_ps) {
                const std::uint64_t overlap_span =
                    std::min(local_ps, net_cursor_ps - kick_ps);
                local_ps = checkedAdd(local_ps, scalePpm(overlap_span, cfg.sm_contention_ppm));
            }
            gpu_cursor_ps = checkedAdd(kick_ps, local_ps);
            total_compute_ps = checkedAdd(total_compute_ps, local_ps);
            subcohort_ready_ps[s] = std::max(gpu_cursor_ps, wire_finish_ps);
        }
    }

    std::uint64_t total_period_ps = gpu_cursor_ps;
    for (std::uint64_t rdy : subcohort_ready_ps) {
        total_period_ps = std::max(total_period_ps, rdy);
    }

    const std::uint64_t exposed_ps =
        total_period_ps > total_compute_ps ? (total_period_ps - total_compute_ps) : 0ULL;
    const std::uint64_t hidden_ps =
        amplified_collective_ps > exposed_ps ? (amplified_collective_ps - exposed_ps) : 0ULL;
    const std::uint32_t eff_ppm =
        amplified_collective_ps > 0ULL
            ? static_cast<std::uint32_t>(
                  (checkedMul(hidden_ps, 1'000'000ULL)) / amplified_collective_ps)
            : 1'000'000U;

    simllm_sched_stage_overlap_result res{};
    res.total_period_ps = total_period_ps;
    res.total_compute_ps = total_compute_ps;
    res.raw_collective_ps = raw_collective_ps;
    res.amplified_collective_ps = amplified_collective_ps;
    res.exposed_collective_ps = exposed_ps;
    res.hidden_collective_ps = hidden_ps;
    res.overlap_efficiency_ppm = eff_ppm;
    return res;
}

simllm_sched_selective_stage_overlap_result simulateSelectiveStageResequencedSchedule(
    const simllm_sched_selective_stage_overlap_config& cfg,
    const std::vector<simllm_sched_selective_stage_desc>& stages) {
    if (cfg.version != SIMLLM_SCHED_COLL_ABI_VERSION) {
        throw std::invalid_argument("unsupported selective stage overlap config version");
    }
    if (cfg.max_subcohorts == 0U || cfg.max_subcohorts > 64U) {
        throw std::invalid_argument("max_subcohorts must be between 1 and 64");
    }
    if (cfg.reserve_table_capacity == 0U) {
        throw std::invalid_argument("reserve_table_capacity must be positive");
    }
    if (cfg.tail_amplification_ppm < 1'000'000U) {
        throw std::invalid_argument("tail_amplification_ppm must be >= 1,000,000");
    }
    if (cfg.sm_contention_ppm >= 1'000'000U) {
        throw std::invalid_argument("sm_contention_ppm must be < 1,000,000");
    }
    if (stages.empty()) {
        throw std::invalid_argument("stages must be non-empty");
    }

    const std::size_t max_s = static_cast<std::size_t>(cfg.max_subcohorts);
    std::uint64_t gpu_cursor_ps = 0ULL;
    std::uint64_t net_cursor_ps = 0ULL;
    std::vector<std::uint64_t> subcohort_ready_ps(max_s, 0ULL);

    std::uint64_t total_compute_ps = 0ULL;
    std::uint64_t raw_collective_ps = 0ULL;
    std::uint64_t amplified_collective_ps = 0ULL;
    std::uint64_t total_ops = 0ULL;

    const auto scalePpm = [](std::uint64_t val, std::uint32_t ppm) -> std::uint64_t {
        return ceilDiv(checkedMul(val, static_cast<std::uint64_t>(ppm)), 1'000'000ULL);
    };

    for (const simllm_sched_selective_stage_desc& st : stages) {
        if (st.stage_subcohort_count != 1U && st.stage_subcohort_count != cfg.max_subcohorts) {
            throw std::invalid_argument(
                "stage_subcohort_count must be 1 (unified) or max_subcohorts (split)");
        }
        if (st.stage_subcohort_count == 1U) {
            std::uint64_t all_ready_ps = 0ULL;
            for (std::uint64_t rdy : subcohort_ready_ps) {
                all_ready_ps = std::max(all_ready_ps, rdy);
            }
            const std::uint64_t start_ps = std::max(gpu_cursor_ps, all_ready_ps);

            std::uint64_t pre_ps = st.pre_collective_compute_ps;
            if (cfg.sm_contention_ppm > 0U && net_cursor_ps > start_ps) {
                const std::uint64_t overlap_span = std::min(pre_ps, net_cursor_ps - start_ps);
                pre_ps = checkedAdd(pre_ps, scalePpm(overlap_span, cfg.sm_contention_ppm));
            }
            const std::uint64_t kick_ps = checkedAdd(start_ps, pre_ps);
            total_compute_ps = checkedAdd(total_compute_ps, pre_ps);

            const std::uint64_t amp_wire_ps =
                scalePpm(st.collective_wire_ps, cfg.tail_amplification_ppm);
            raw_collective_ps = checkedAdd(raw_collective_ps, st.collective_wire_ps);
            amplified_collective_ps = checkedAdd(amplified_collective_ps, amp_wire_ps);
            total_ops = checkedAdd(
                total_ops, static_cast<std::uint64_t>(st.collective_ops_per_subcohort));

            std::uint64_t wire_finish_ps = kick_ps;
            if (amp_wire_ps > 0ULL) {
                const std::uint64_t net_start = std::max(net_cursor_ps, kick_ps);
                wire_finish_ps = checkedAdd(net_start, amp_wire_ps);
                net_cursor_ps = wire_finish_ps;
            }

            std::uint64_t local_ps = st.overlap_local_compute_ps;
            if (cfg.sm_contention_ppm > 0U && local_ps > 0ULL && net_cursor_ps > kick_ps) {
                const std::uint64_t overlap_span = std::min(local_ps, net_cursor_ps - kick_ps);
                local_ps = checkedAdd(local_ps, scalePpm(overlap_span, cfg.sm_contention_ppm));
            }
            gpu_cursor_ps = checkedAdd(kick_ps, local_ps);
            total_compute_ps = checkedAdd(total_compute_ps, local_ps);
            const std::uint64_t done_ps = std::max(gpu_cursor_ps, wire_finish_ps);
            std::fill(subcohort_ready_ps.begin(), subcohort_ready_ps.end(), done_ps);
        } else {
            for (std::size_t s = 0; s < max_s; ++s) {
                const std::uint64_t start_ps = std::max(gpu_cursor_ps, subcohort_ready_ps[s]);

                std::uint64_t pre_ps = st.pre_collective_compute_ps;
                if (cfg.sm_contention_ppm > 0U && net_cursor_ps > start_ps) {
                    const std::uint64_t overlap_span = std::min(pre_ps, net_cursor_ps - start_ps);
                    pre_ps = checkedAdd(pre_ps, scalePpm(overlap_span, cfg.sm_contention_ppm));
                }
                const std::uint64_t kick_ps = checkedAdd(start_ps, pre_ps);
                total_compute_ps = checkedAdd(total_compute_ps, pre_ps);

                const std::uint64_t amp_wire_ps =
                    scalePpm(st.collective_wire_ps, cfg.tail_amplification_ppm);
                raw_collective_ps = checkedAdd(raw_collective_ps, st.collective_wire_ps);
                amplified_collective_ps = checkedAdd(amplified_collective_ps, amp_wire_ps);
                total_ops = checkedAdd(
                    total_ops, static_cast<std::uint64_t>(st.collective_ops_per_subcohort));

                std::uint64_t wire_finish_ps = kick_ps;
                if (amp_wire_ps > 0ULL) {
                    const std::uint64_t net_start = std::max(net_cursor_ps, kick_ps);
                    wire_finish_ps = checkedAdd(net_start, amp_wire_ps);
                    net_cursor_ps = wire_finish_ps;
                }

                /* Run stage-level independent local overlap work after the final
                 * sub-cohort kicks its collective, since sub-cohorts 0..S-2 are
                 * already hidden behind subsequent sub-cohorts' pre-compute. */
                std::uint64_t local_ps =
                    (s + 1U == max_s) ? st.overlap_local_compute_ps : 0ULL;
                if (cfg.sm_contention_ppm > 0U && local_ps > 0ULL && net_cursor_ps > kick_ps) {
                    const std::uint64_t overlap_span =
                        std::min(local_ps, net_cursor_ps - kick_ps);
                    local_ps =
                        checkedAdd(local_ps, scalePpm(overlap_span, cfg.sm_contention_ppm));
                }
                gpu_cursor_ps = checkedAdd(kick_ps, local_ps);
                total_compute_ps = checkedAdd(total_compute_ps, local_ps);
                subcohort_ready_ps[s] = std::max(gpu_cursor_ps, wire_finish_ps);
            }
        }
    }

    if (total_ops > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("selective stage collective op count overflow");
    }

    std::uint64_t total_period_ps = gpu_cursor_ps;
    for (std::uint64_t rdy : subcohort_ready_ps) {
        total_period_ps = std::max(total_period_ps, rdy);
    }

    const std::uint64_t exposed_ps =
        total_period_ps > total_compute_ps ? (total_period_ps - total_compute_ps) : 0ULL;
    const std::uint64_t hidden_ps =
        amplified_collective_ps > exposed_ps ? (amplified_collective_ps - exposed_ps) : 0ULL;
    const std::uint32_t eff_ppm =
        amplified_collective_ps > 0ULL
            ? static_cast<std::uint32_t>(
                  (checkedMul(hidden_ps, 1'000'000ULL)) / amplified_collective_ps)
            : 1'000'000U;
    const auto ops_u32 = static_cast<std::uint32_t>(total_ops);

    simllm_sched_selective_stage_overlap_result res{};
    res.total_period_ps = total_period_ps;
    res.total_compute_ps = total_compute_ps;
    res.raw_collective_ps = raw_collective_ps;
    res.amplified_collective_ps = amplified_collective_ps;
    res.exposed_collective_ps = exposed_ps;
    res.hidden_collective_ps = hidden_ps;
    res.total_collective_ops = ops_u32;
    res.fits_reserve_table = (ops_u32 <= cfg.reserve_table_capacity) ? 1U : 0U;
    res.overlap_efficiency_ppm = eff_ppm;
    return res;
}

simllm_sched_l7_nullnet_result simulateL7PacketizedNullNetwork(
    const simllm_sched_coll_hw_config& cfg,
    std::uint32_t mode,
    std::uint64_t payload_bytes_per_rank) {
    validateHwConfig(cfg);
    if (mode > SIMLLM_SCHED_COLL_OWNER_REDUCE) {
        throw std::invalid_argument("invalid L7 null-network collective mode");
    }
    if (payload_bytes_per_rank == 0ULL) {
        throw std::invalid_argument("payload_bytes_per_rank must be positive");
    }

    const std::uint64_t payload_per_frame =
        checkedMul(static_cast<std::uint64_t>(cfg.frame_beats - 1U), 64ULL);
    const std::uint64_t frame_bytes =
        checkedMul(static_cast<std::uint64_t>(cfg.frame_beats), 64ULL);
    const std::uint64_t peers = static_cast<std::uint64_t>(cfg.rank_count - 1U);
    const std::uint64_t ranks = static_cast<std::uint64_t>(cfg.rank_count);

    /* Per-rank wire payload transmitted across the fabric by collective mode:
     *   FullAllReduce: 2 * (N-1)/N * B  (reduce-scatter + all-gather)
     *   GroupTranspose: (N-1)/N * B     (all-to-all peer transpose)
     *   OwnerMulticast: (N-1) * (B/N)   (owner broadcasts 1/N shard to N-1 peers)
     *   OwnerReduce:    (N-1)/N * B     (peers send partials to 1/N owners)
     */
    std::uint64_t tx_payload = 0ULL;
    if (mode == SIMLLM_SCHED_COLL_FULL_ALLREDUCE) {
        tx_payload = ceilDiv(checkedMul(payload_bytes_per_rank, 2ULL * peers), ranks);
    } else {
        tx_payload = ceilDiv(checkedMul(payload_bytes_per_rank, peers), ranks);
    }

    const std::uint64_t frames = std::max<std::uint64_t>(
        peers, ceilDiv(tx_payload, payload_per_frame));
    const std::uint64_t wire_bytes = checkedMul(frames, frame_bytes);

    const std::uint64_t aggregate_bps =
        checkedMul(static_cast<std::uint64_t>(cfg.lanes_per_rank), cfg.lane_rate_bps);
    /* bits * 1e12 / bps = bytes * 8e12 / bps; divide bps by 1e6 first when exact. */
    const std::uint64_t bps_mhz = std::max<std::uint64_t>(1ULL, aggregate_bps / 1'000'000ULL);
    const std::uint64_t serialization_ps =
        ceilDiv(checkedMul(wire_bytes, 8'000'000ULL), bps_mhz);

    /* PCIe DMA service across single (32..41 B/clk) vs dual striped (64 B/clk) bridge. */
    const std::uint64_t dma_bpc = (cfg.dual_pcie_endpoints == 1U) ? 64ULL : 32ULL;
    const std::uint64_t dma_cycles = ceilDiv(payload_bytes_per_rank, dma_bpc) + 34ULL;
    const std::uint64_t pcie_dma_ps = checkedMul(dma_cycles, cfg.core_clock_period_ps);
    const std::uint64_t propagation_ps =
        checkedMul(cfg.calendar_flight_cycles, cfg.core_clock_period_ps);

    /* Pipelined store-and-forward + cut-through DMA overlap: wire serialization
     * and PCIe DMA stream concurrently chunk-by-chunk after first frame flight. */
    const std::uint64_t stream_ps = std::max(serialization_ps, pcie_dma_ps);
    const std::uint64_t first_frame_ps =
        ceilDiv(checkedMul(frame_bytes, 8'000'000ULL), bps_mhz);
    const std::uint64_t completion_ps =
        checkedAdd(checkedAdd(propagation_ps, first_frame_ps), stream_ps);

    const std::uint64_t dwnd_bytes =
        std::min(cfg.port_buffer_bytes, checkedMul(peers, frame_bytes));

    simllm_sched_l7_nullnet_result res{};
    res.payload_bytes_per_rank = payload_bytes_per_rank;
    res.wire_bytes_per_rank = wire_bytes;
    res.frame_count_per_rank = frames;
    res.serialization_ps = serialization_ps;
    res.pcie_dma_ps = pcie_dma_ps;
    res.propagation_ps = propagation_ps;
    res.completion_ps = completion_ps;
    res.pacing_window_bytes = dwnd_bytes;
    res.zero_drop_guaranteed = (dwnd_bytes <= cfg.port_buffer_bytes) ? 1U : 0U;
    res.tail_amplification_ppm = 1'000'000U;
    return res;
}

simllm_dual_ep_bridge_config defaultDualEpBridgeConfig() noexcept {
    simllm_dual_ep_bridge_config cfg{};
    cfg.version = SIMLLM_SCHED_COLL_ABI_VERSION;
    cfg.policy = SIMLLM_DUAL_EP_POLICY_SOFT_CAP_1TO4;
    cfg.line_bytes = 64U;
    cfg.burst_lines = 4U;
    cfg.src_open_bursts = 124U;
    cfg.rob_lines = 512U;
    cfg.ordq_bursts = 128U;
    cfg.rreq_fifo_entries[0] = 512U;
    cfg.rreq_fifo_entries[1] = 512U;
    cfg.cpl_payload_lines[0] = 108U;
    cfg.cpl_payload_lines[1] = 193U;
    cfg.soft_ep0_lines = 96U;
    cfg.imbalanced_weight[0] = 1U;
    cfg.imbalanced_weight[1] = 4U;
    cfg.imbalanced_policy_lines = 240U;
    cfg.bounded_ep_caps[0] = 108U;
    cfg.bounded_ep_caps[1] = 192U;
    cfg.bounded_weight[0] = 9U;
    cfg.bounded_weight[1] = 16U;
    cfg.bounded_policy_lines = 300U;
    cfg.rtt_cycles = 400U;
    cfg.completion_duty_num = 99U;
    cfg.completion_duty_den = 128U;
    cfg.shared_return_lines_per_clk = 1U;
    cfg.source_ring_rows = 64U;
    return cfg;
}

simllm_dual_ep_bridge_result simulateDualEpHostBridge(
    const simllm_dual_ep_bridge_config& cfg,
    std::uint32_t total_rows) {
    if (cfg.version != SIMLLM_SCHED_COLL_ABI_VERSION) {
        throw std::invalid_argument("unsupported dual-EP bridge ABI version");
    }
    if (cfg.policy > SIMLLM_DUAL_EP_POLICY_BOUNDED_CAPACITY || total_rows == 0U
        || cfg.line_bytes == 0U || cfg.burst_lines == 0U || cfg.src_open_bursts == 0U
        || cfg.rob_lines < cfg.burst_lines || cfg.ordq_bursts == 0U
        || cfg.rtt_cycles == 0U || cfg.completion_duty_num == 0U
        || cfg.completion_duty_den == 0U
        || cfg.completion_duty_num > cfg.completion_duty_den
        || cfg.shared_return_lines_per_clk == 0U || cfg.source_ring_rows == 0U) {
        throw std::invalid_argument("invalid dual-EP bridge configuration");
    }
    const std::uint32_t burst_bytes = cfg.line_bytes * cfg.burst_lines;
    if (4096U % burst_bytes != 0U) {
        throw std::invalid_argument("4096 B row must divide evenly into burst_bytes");
    }
    const std::uint32_t bursts_per_row = 4096U / burst_bytes;
    const std::uint32_t lines_per_row = 4096U / cfg.line_bytes;
    const std::uint32_t total_bursts = total_rows * bursts_per_row;
    const std::uint64_t total_target_lines =
        static_cast<std::uint64_t>(total_rows) * lines_per_row;

    const std::uint32_t ep1_aligned_cpl =
        (cfg.cpl_payload_lines[1] / cfg.burst_lines) * cfg.burst_lines;
    std::uint32_t eff_cpl_caps[2]{};
    std::uint32_t policy_lines = 0U;
    if (cfg.policy == SIMLLM_DUAL_EP_POLICY_SOFT_CAP_1TO4) {
        if (cfg.imbalanced_policy_lines <= ep1_aligned_cpl) {
            throw std::invalid_argument("imbalanced_policy_lines must exceed EP1 window");
        }
        eff_cpl_caps[0] = cfg.imbalanced_policy_lines - ep1_aligned_cpl;
        eff_cpl_caps[1] = ep1_aligned_cpl;
        policy_lines = cfg.imbalanced_policy_lines;
    } else {
        eff_cpl_caps[0] = cfg.bounded_ep_caps[0];
        eff_cpl_caps[1] = cfg.bounded_ep_caps[1];
        policy_lines = cfg.bounded_policy_lines;
    }

    const std::uint64_t mux_cap_milli =
        static_cast<std::uint64_t>(cfg.shared_return_lines_per_clk)
        * cfg.line_bytes * 1000ULL;
    const std::uint64_t analytical_raw_milli =
        (static_cast<std::uint64_t>(cfg.line_bytes) * policy_lines
         * cfg.completion_duty_num * 1000ULL)
        / (static_cast<std::uint64_t>(cfg.rtt_cycles) * cfg.completion_duty_den);
    const std::uint64_t analytical_milli = std::min(mux_cap_milli, analytical_raw_milli);

    /* Scaled integer turnaround in units of completion_duty_num:
     * turnaround_scaled = rtt_cycles * completion_duty_den (exact rational arithmetic). */
    const std::uint64_t turnaround_scaled =
        static_cast<std::uint64_t>(cfg.rtt_cycles) * cfg.completion_duty_den;
    const std::uint64_t duty_num = cfg.completion_duty_num;

    std::uint32_t outstanding[2]{0U, 0U};
    std::deque<std::size_t> rreq_fifo[2];
    std::deque<std::pair<std::uint64_t, std::size_t>> cpl_wire[2];
    std::deque<std::uint64_t> cpl_credit_rel_scaled[2];
    std::deque<std::size_t> cpl_ready_lines[2];
    std::uint32_t cpl_inflight[2]{0U, 0U};

    std::vector<std::uint32_t> rob_valid_lines;
    rob_valid_lines.reserve(total_bursts);
    std::size_t rob_head_burst = 0U;
    std::uint32_t rob_retire_rem = 0U;
    std::uint64_t retired_lines = 0ULL;

    std::uint32_t return_turn = 0U;
    std::uint32_t issued_bursts = 0U;
    std::uint32_t src_open = 0U;
    std::uint32_t am_busy = 0U;
    bool ep0_prefer_q = false;

    std::uint64_t first_row_clk = 0ULL;
    std::uint64_t last_row_clk = 0ULL;
    std::uint32_t max_rreq[2]{0U, 0U};
    std::uint32_t max_cpl[2]{0U, 0U};

    const std::uint64_t max_clks =
        static_cast<std::uint64_t>(total_bursts) * 32ULL
        + static_cast<std::uint64_t>(cfg.rtt_cycles) * 16ULL + 10000ULL;

    std::uint64_t clk = 0ULL;
    for (; clk < max_clks; ++clk) {
        const std::uint64_t clk_scaled = clk * duty_num;
        for (int ep = 0; ep < 2; ++ep) {
            while (!cpl_credit_rel_scaled[ep].empty()
                   && cpl_credit_rel_scaled[ep].front() <= clk_scaled) {
                cpl_credit_rel_scaled[ep].pop_front();
                cpl_inflight[ep] -= cfg.burst_lines;
            }
            while (!rreq_fifo[ep].empty()
                   && (cpl_inflight[ep] + cfg.burst_lines <= eff_cpl_caps[ep])) {
                const std::size_t b_idx = rreq_fifo[ep].front();
                rreq_fifo[ep].pop_front();
                cpl_inflight[ep] += cfg.burst_lines;
                cpl_wire[ep].emplace_back(clk + cfg.rtt_cycles, b_idx);
                cpl_credit_rel_scaled[ep].push_back(clk_scaled + turnaround_scaled);
            }
            max_rreq[ep] = std::max<std::uint32_t>(
                max_rreq[ep], static_cast<std::uint32_t>(rreq_fifo[ep].size()));
            max_cpl[ep] = std::max(max_cpl[ep], cpl_inflight[ep]);

            while (!cpl_wire[ep].empty() && cpl_wire[ep].front().first <= clk) {
                const std::size_t b_idx = cpl_wire[ep].front().second;
                cpl_wire[ep].pop_front();
                for (std::uint32_t ln = 0U; ln < cfg.burst_lines; ++ln) {
                    cpl_ready_lines[ep].push_back(b_idx);
                }
            }
        }

        for (std::uint32_t mux = 0U; mux < cfg.shared_return_lines_per_clk; ++mux) {
            const bool has0 = !cpl_ready_lines[0].empty();
            const bool has1 = !cpl_ready_lines[1].empty();
            if (has0 || has1) {
                const int ret_ep = (has1 && (!has0 || return_turn == 1U)) ? 1 : 0;
                return_turn = 1U - static_cast<std::uint32_t>(ret_ep);
                const std::size_t b_idx = cpl_ready_lines[ret_ep].front();
                cpl_ready_lines[ret_ep].pop_front();
                rob_valid_lines[b_idx] += 1U;
                outstanding[ret_ep] -= 1U;
            }
        }

        if (rob_retire_rem > 0U) {
            rob_retire_rem -= 1U;
            retired_lines += 1ULL;
            if (retired_lines == lines_per_row) {
                first_row_clk = clk;
            }
            if (retired_lines == total_target_lines) {
                last_row_clk = clk;
            }
            if (rob_retire_rem == 0U) {
                src_open -= 1U;
                rob_head_burst += 1U;
            }
        }
        if (rob_retire_rem == 0U && rob_head_burst < rob_valid_lines.size()
            && rob_valid_lines[rob_head_burst] == cfg.burst_lines) {
            rob_retire_rem = cfg.burst_lines;
        }

        const std::uint32_t ready_rows =
            static_cast<std::uint32_t>(retired_lines / lines_per_row);
        const bool prev_prefer = ep0_prefer_q;
        bool bal_room[2]{true, true};
        if (cfg.policy == SIMLLM_DUAL_EP_POLICY_SOFT_CAP_1TO4) {
            ep0_prefer_q =
                (outstanding[0] < cfg.soft_ep0_lines)
                && (static_cast<std::uint64_t>(cfg.imbalanced_weight[1]) * outstanding[0]
                    < static_cast<std::uint64_t>(cfg.imbalanced_weight[0]) * outstanding[1]);
        } else {
            ep0_prefer_q =
                (static_cast<std::uint64_t>(cfg.bounded_weight[1]) * outstanding[0]
                 < static_cast<std::uint64_t>(cfg.bounded_weight[0]) * outstanding[1]);
            bal_room[0] =
                cfg.bounded_ep_caps[0] > 3U
                && outstanding[0] < (cfg.bounded_ep_caps[0] - 3U);
            bal_room[1] =
                cfg.bounded_ep_caps[1] > 3U
                && outstanding[1] < (cfg.bounded_ep_caps[1] - 3U);
        }

        const bool rq_room0 =
            (rreq_fifo[0].size() + cfg.burst_lines) <= cfg.rreq_fifo_entries[0];
        const bool rq_room1 =
            (rreq_fifo[1].size() + cfg.burst_lines) <= cfg.rreq_fifo_entries[1];
        const bool avail0 = rq_room0 && bal_room[0];
        const bool avail1 = rq_room1 && bal_room[1];

        if (am_busy > 0U) {
            am_busy -= 1U;
        } else {
            const std::uint32_t issue_row = issued_bursts / bursts_per_row;
            const std::size_t ordq_used = rob_valid_lines.size() - rob_head_burst;
            const std::uint64_t rob_used_lines =
                static_cast<std::uint64_t>(ordq_used) * cfg.burst_lines;
            if (issued_bursts < total_bursts
                && (issue_row - ready_rows) < cfg.source_ring_rows
                && src_open < cfg.src_open_bursts
                && (cfg.rob_lines - rob_used_lines) >= cfg.burst_lines
                && ordq_used < cfg.ordq_bursts
                && (avail0 || avail1)) {
                int ep = 1;
                if (!avail0) {
                    ep = 1;
                } else if (!avail1) {
                    ep = 0;
                } else {
                    ep = prev_prefer ? 0 : 1;
                }
                const std::size_t b_idx = rob_valid_lines.size();
                rob_valid_lines.push_back(0U);
                outstanding[ep] += cfg.burst_lines;
                rreq_fifo[ep].push_back(b_idx);
                issued_bursts += 1U;
                src_open += 1U;
                am_busy = 1U;
            }
        }

        if (retired_lines == total_target_lines) {
            break;
        }
    }

    const std::uint64_t span_clks =
        (total_rows > 1U && last_row_clk > first_row_clk)
            ? (last_row_clk - first_row_clk)
            : std::max<std::uint64_t>(1ULL, last_row_clk);
    const std::uint64_t span_bytes =
        total_rows > 1U
            ? static_cast<std::uint64_t>(total_rows - 1U) * 4096ULL
            : 4096ULL;

    simllm_dual_ep_bridge_result res{};
    res.elapsed_cycles = clk + 1ULL;
    res.first_row_ready_cycle = first_row_clk;
    res.last_row_ready_cycle = last_row_clk;
    res.sustained_milli_bpc = (span_bytes * 1000ULL) / span_clks;
    res.analytical_milli_bpc = analytical_milli;
    res.retired_lines = retired_lines;
    res.max_rreq_fifo_bursts[0] = max_rreq[0];
    res.max_rreq_fifo_bursts[1] = max_rreq[1];
    res.max_cpl_inflight_lines[0] = max_cpl[0];
    res.max_cpl_inflight_lines[1] = max_cpl[1];
    return res;
}

}  // namespace simllm::rnic

extern "C" {

void simllm_sched_coll_default_hw_config(simllm_sched_coll_hw_config* out_cfg) {
    if (out_cfg != nullptr) {
        *out_cfg = simllm::rnic::defaultScheduledCollectiveHwConfig();
    }
}

void simllm_sched_coll_default_duplex_drift_config(
    simllm_sched_coll_duplex_drift_config* out_cfg) {
    if (out_cfg != nullptr) {
        *out_cfg = simllm::rnic::defaultDuplexDriftConfig();
    }
}

void simllm_sched_coll_balanced_duplex_drift_config(
    simllm_sched_coll_duplex_drift_config* out_cfg) {
    if (out_cfg != nullptr) {
        *out_cfg = simllm::rnic::balancedDuplexDriftConfig();
    }
}

int simllm_sched_coll_simulate_op(
    const simllm_sched_coll_hw_config* cfg,
    uint32_t mode,
    uint32_t rows,
    simllm_sched_coll_op_result* out_result) {
    if (cfg == nullptr || out_result == nullptr) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
    try {
        *out_result = simllm::rnic::simulateScheduledCollectiveOp(*cfg, mode, rows);
        return SIMLLM_SCHED_COLL_OK;
    } catch (const std::overflow_error&) {
        return SIMLLM_SCHED_COLL_ERR_OVERFLOW;
    } catch (const std::exception&) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
}

int simllm_sched_coll_simulate_duplex_op(
    const simllm_sched_coll_hw_config* cfg,
    const simllm_sched_coll_duplex_drift_config* duplex_cfg,
    uint32_t mode,
    uint32_t rows,
    simllm_sched_coll_op_result* out_result) {
    if (cfg == nullptr || duplex_cfg == nullptr || out_result == nullptr) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
    try {
        *out_result = simllm::rnic::simulateDuplexScheduledCollectiveOp(
            *cfg, *duplex_cfg, mode, rows);
        return SIMLLM_SCHED_COLL_OK;
    } catch (const std::overflow_error&) {
        return SIMLLM_SCHED_COLL_ERR_OVERFLOW;
    } catch (const std::exception&) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
}

int simllm_sched_rx_mux_simulate(
    const simllm_sched_coll_hw_config* cfg,
    uint64_t pipe_a_frames,
    uint64_t pipe_b_frames,
    uint32_t disjoint_peer_banks,
    simllm_sched_rx_mux_result* out_result) {
    if (cfg == nullptr || out_result == nullptr) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
    try {
        *out_result = simllm::rnic::simulateDualPipeRxMux(
            *cfg, pipe_a_frames, pipe_b_frames, disjoint_peer_banks != 0U);
        return SIMLLM_SCHED_COLL_OK;
    } catch (const std::overflow_error&) {
        return SIMLLM_SCHED_COLL_ERR_OVERFLOW;
    } catch (const std::exception&) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
}

int simllm_sched_stage_overlap_simulate(
    const simllm_sched_stage_overlap_config* cfg,
    const simllm_sched_stage_desc* stages,
    size_t stage_count,
    simllm_sched_stage_overlap_result* out_result) {
    if (cfg == nullptr || stages == nullptr || stage_count == 0U || out_result == nullptr) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
    try {
        const std::vector<simllm_sched_stage_desc> vec(stages, stages + stage_count);
        *out_result = simllm::rnic::simulateStageResequencedSchedule(*cfg, vec);
        return SIMLLM_SCHED_COLL_OK;
    } catch (const std::overflow_error&) {
        return SIMLLM_SCHED_COLL_ERR_OVERFLOW;
    } catch (const std::exception&) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
}

int simllm_sched_selective_stage_overlap_simulate(
    const simllm_sched_selective_stage_overlap_config* cfg,
    const simllm_sched_selective_stage_desc* stages,
    size_t stage_count,
    simllm_sched_selective_stage_overlap_result* out_result) {
    if (cfg == nullptr || stages == nullptr || stage_count == 0U || out_result == nullptr) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
    try {
        const std::vector<simllm_sched_selective_stage_desc> vec(stages, stages + stage_count);
        *out_result = simllm::rnic::simulateSelectiveStageResequencedSchedule(*cfg, vec);
        return SIMLLM_SCHED_COLL_OK;
    } catch (const std::overflow_error&) {
        return SIMLLM_SCHED_COLL_ERR_OVERFLOW;
    } catch (const std::exception&) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
}

int simllm_sched_l7_nullnet_collective(
    const simllm_sched_coll_hw_config* cfg,
    uint32_t mode,
    uint64_t payload_bytes_per_rank,
    simllm_sched_l7_nullnet_result* out_result) {
    if (cfg == nullptr || out_result == nullptr) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
    try {
        *out_result = simllm::rnic::simulateL7PacketizedNullNetwork(
            *cfg, mode, payload_bytes_per_rank);
        return SIMLLM_SCHED_COLL_OK;
    } catch (const std::overflow_error&) {
        return SIMLLM_SCHED_COLL_ERR_OVERFLOW;
    } catch (const std::exception&) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
}

void simllm_dual_ep_bridge_default_config(
    simllm_dual_ep_bridge_config* out_cfg) {
    if (out_cfg != nullptr) {
        *out_cfg = simllm::rnic::defaultDualEpBridgeConfig();
    }
}

int simllm_dual_ep_bridge_simulate(
    const simllm_dual_ep_bridge_config* cfg,
    uint32_t total_rows,
    simllm_dual_ep_bridge_result* out_result) {
    if (cfg == nullptr || out_result == nullptr) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
    try {
        *out_result = simllm::rnic::simulateDualEpHostBridge(*cfg, total_rows);
        return SIMLLM_SCHED_COLL_OK;
    } catch (const std::overflow_error&) {
        return SIMLLM_SCHED_COLL_ERR_OVERFLOW;
    } catch (const std::exception&) {
        return SIMLLM_SCHED_COLL_ERR_ARG;
    }
}

}  // extern "C"
