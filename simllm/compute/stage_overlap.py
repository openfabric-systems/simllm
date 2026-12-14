"""Modular decoupled kernel-vs-network and stage-resequenced single-queue overlap.

Models four composable components that mirror the native C++ cycle-level engine
in ``simllm/backends/rnic/include/simllm/rnic/scheduled_collective_cmodel.h``:

1. ``TailFreeKernelProfile``: tail-free sequential single-queue GPU kernel timing
   module scalable across 8, 16, 32, and 64 symmetric ranks.
2. ``StripedDualEndpointPcieConfig``: single- vs bit-8-striped dual-endpoint
   PCIe Gen3/Gen4 DMA bridge parameters (250 MHz HIP / 166.67 MHz core AXI).
3. ``PacketizedL7NullNetwork``: L7-scheduled packetized null-network collective
   and dual-pipe 2x512-bit RX serializer model with zero switch-buffer tail.
4. ``StageResequencedSingleQueuePlanner``: single-command-queue stage-resequenced
   implicit time-barrier overlap planner (comparing non-overlapped schedules,
   2-subcohort stage overlap including MoE active-expert union weight
   duplication, zero-duplication intra-layer overlap, and conventional
   multi-rank tail-amplified collectives).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

from simllm.compute.provider import GpuSpec
from simllm.compute.qwen4_hybrid_stages import (
    Qwen4HybridConfig,
    analyze_qwen4_stage_roofline,
    qwen4_moe_split_duplication_bytes_per_rank,
)
from simllm.compute.volta import V100_STREAM_HMMA_FP16


class ScheduledCollectiveMode(IntEnum):
    """Collective dataflow modes matching ``scheduled_collective_cmodel.h``."""

    FULL_ALLREDUCE = 0
    GROUP_TRANSPOSE = 1
    OWNER_MULTICAST = 2
    OWNER_REDUCE = 3


@dataclass(frozen=True, kw_only=True)
class StripedDualEndpointPcieConfig:
    """Cycle-level PCIe single- vs dual-endpoint striped DMA configuration."""

    dual_pcie_endpoints: bool = True
    core_clock_period_ps: int = 6000  # 166.67 MHz core AXI clock
    ep_clock_period_ps: int = 4000    # 250.00 MHz PCIe HIP clock

    def __post_init__(self) -> None:
        if self.core_clock_period_ps <= 0 or self.ep_clock_period_ps <= 0:
            raise ValueError("clock periods must be positive")


@dataclass(frozen=True, kw_only=True)
class DuplexBarClockDriftConfig:
    """Full-duplex PCIe BAR read-under-write service curve and clock-drift config.

    Mirrors ``simllm_sched_coll_duplex_drift_config`` in
    ``scheduled_collective_cmodel.h`` bit-for-bit.
    """

    read_under_write_bpc: int = 16
    pre_read_bpc: int = 16
    mode1_overflow_bpc: int = 13
    source_ring_bytes: int = 32 * 4096
    mode1_overflow_tlb_cycles: int = 1000
    read_rtt_cycles: int = 200
    pre_rtt_cycles: int = 160
    flight_ns: int = 3000
    guard_ns: int = 3000
    intra_domain_drift_milli_ppm: int = 11_300
    cross_domain_drift_milli_ppm: int = 14_380
    session_horizon_cycles: int = 150_000_000
    reference_horizon_cycles: int = 150_000_000
    t0_skew_cycles: int = 155
    wrfence_base_cycles: tuple[int, int, int, int] = (480, 960, 480, 720)
    wrfence_horizon_drift_cycles: int = 1600
    gmmu_pte_lead_ps: int = 18_000_000

    def __post_init__(self) -> None:
        if (
            self.read_under_write_bpc <= 0
            or self.pre_read_bpc <= 0
            or self.mode1_overflow_bpc <= 0
        ):
            raise ValueError("duplex BAR read byte-per-clock rates must be positive")
        if self.source_ring_bytes < 4096:
            raise ValueError("source_ring_bytes must be >= 4096")
        if self.reference_horizon_cycles <= 0:
            raise ValueError("reference_horizon_cycles must be positive")
        if len(self.wrfence_base_cycles) != 4:
            raise ValueError("wrfence_base_cycles must have 4 entries")


def balanced_duplex_bar_clock_drift_config(
    *,
    session_horizon_cycles: int = 120_000_000,
) -> DuplexBarClockDriftConfig:
    """Balanced dual-endpoint completion-credit BAR read + 64-row ring preset."""
    return DuplexBarClockDriftConfig(
        read_under_write_bpc=36,
        pre_read_bpc=52,
        mode1_overflow_bpc=36,
        source_ring_bytes=64 * 4096,
        mode1_overflow_tlb_cycles=0,
        read_rtt_cycles=140,
        pre_rtt_cycles=120,
        flight_ns=1200,
        guard_ns=900,
        session_horizon_cycles=session_horizon_cycles,
        t0_skew_cycles=120,
        wrfence_base_cycles=(320, 520, 320, 440),
        wrfence_horizon_drift_cycles=900,
        gmmu_pte_lead_ps=2_000_000,
    )


@dataclass(frozen=True, kw_only=True)
class ScheduledCollectiveOpEstimate:
    """Cycle-level reservation and DMA completion projection for one collective."""

    mode: ScheduledCollectiveMode
    rows: int
    dual_pcie_endpoints: bool
    groups: int
    slots_per_group: int
    slot_cycles: int
    group_cycles: int
    lead_cycles: int
    drain_cycles: int
    span_cycles: int
    calendar_interval_cycles: int
    tb_calendar_cycles: int
    dma_completion_cycles: int
    calendar_interval_ps: int
    dma_completion_ps: int
    input_bytes_per_rank: int
    output_bytes_per_rank: int
    wire_frames_tx_per_rank: int
    ep0_write_lines: int
    ep1_write_lines: int
    ep0_stamps: int
    ep1_stamps: int
    peak_switch_backlog_bytes: int
    tail_amplification_ppm: int = 1_000_000


@dataclass(frozen=True, kw_only=True)
class DualPipeRxMuxEstimate:
    """Cycle-level dual-pipe 2x512-bit packet-beat RX mux projection."""

    elapsed_cycles: int
    elapsed_ps: int
    placed_payload_beats: int
    payload_bytes: int
    effective_payload_gbps_milli: int
    bank_write_collisions: int


@dataclass(frozen=True, kw_only=True)
class L7NullNetCollectiveEstimate:
    """Higher-rank packetized L7-scheduled null-network collective timing."""

    ranks: int
    mode: ScheduledCollectiveMode
    payload_bytes_per_rank: int
    wire_bytes_per_rank: int
    frame_count_per_rank: int
    serialization_ps: int
    pcie_dma_ps: int
    propagation_ps: int
    completion_ps: int
    pacing_window_bytes: int
    zero_drop_guaranteed: bool
    tail_amplification_ppm: int = 1_000_000


class PacketizedL7NullNetwork:
    """L7-scheduled packetized null-network and striped PCIe collective engine.

    Matches the integer cycle arithmetic of ``scheduled_collective_cmodel.cpp``
    bit-for-bit across all four collective modes and higher-rank topologies.
    """

    def __init__(
        self,
        *,
        ranks: int = 8,
        pcie: StripedDualEndpointPcieConfig = StripedDualEndpointPcieConfig(),
        rx_pipes: int = 2,
        frame_beats: int = 17,
        calendar_flight_cycles: int = 500,
        wire_flight_cycles: int = 32,
        lanes_per_rank: int = 4,
        lane_rate_bps: int = 25_000_000_000,
        port_buffer_bytes: int = 262_144,
    ) -> None:
        if ranks < 2 or (ranks & (ranks - 1)) != 0:
            raise ValueError("ranks must be a power of two >= 2")
        if rx_pipes < 1 or rx_pipes > 4:
            raise ValueError("rx_pipes must lie in 1..4")
        if frame_beats < 2:
            raise ValueError("frame_beats must be >= 2")
        if lanes_per_rank <= 0 or lane_rate_bps <= 0:
            raise ValueError("lane geometry must be positive")
        if port_buffer_bytes < 4096:
            raise ValueError("port_buffer_bytes must be >= 4096")
        self.ranks = ranks
        self.pcie = pcie
        self.rx_pipes = rx_pipes
        self.frame_beats = frame_beats
        self.calendar_flight_cycles = calendar_flight_cycles
        self.wire_flight_cycles = wire_flight_cycles
        self.lanes_per_rank = lanes_per_rank
        self.lane_rate_bps = lane_rate_bps
        self.port_buffer_bytes = port_buffer_bytes

    def simulate_collective_op(
        self,
        mode: ScheduledCollectiveMode,
        rows: int,
    ) -> ScheduledCollectiveOpEstimate:
        """Simulate exact calendar and DMA completion cycles for one collective."""
        mode = ScheduledCollectiveMode(mode)
        if rows < self.ranks or rows > 1024:
            raise ValueError("rows out of supported collective range")
        row_quantum = 4 if mode == ScheduledCollectiveMode.FULL_ALLREDUCE else self.ranks
        if (rows % row_quantum) != 0 or (rows % 8) != 0:
            raise ValueError("rows must align to collective group quantum")

        dual = self.pcie.dual_pcie_endpoints
        bpc = 64 if dual else 32
        peers = self.ranks - 1

        if mode == ScheduledCollectiveMode.FULL_ALLREDUCE:
            slots, in_b, out_b = 4 * peers, 16384, 16384
        elif mode == ScheduledCollectiveMode.GROUP_TRANSPOSE:
            slots, in_b, out_b = peers, 8192, 8192
        elif mode == ScheduledCollectiveMode.OWNER_MULTICAST:
            slots, in_b, out_b = 4 * self.ranks, 4096, 4096 * self.ranks
        else:
            slots, in_b, out_b = 4 * peers, 4096 * self.ranks, 4096

        groups = rows // row_quantum
        slot_cycles = max(self.frame_beats, math.ceil(max(in_b, out_b) / (slots * bpc)))
        group_cycles = slots * slot_cycles

        phase_a = 0
        phase_b = 0
        if mode == ScheduledCollectiveMode.FULL_ALLREDUCE:
            phase_a = math.ceil((self.calendar_flight_cycles + 160) / group_cycles)
            phase_b = phase_a
        elif mode == ScheduledCollectiveMode.OWNER_REDUCE:
            phase_a = math.ceil((self.calendar_flight_cycles + 480) / group_cycles)

        lead_cycles = self.calendar_flight_cycles + math.ceil(in_b / bpc)
        drain_extra = 160 if mode == ScheduledCollectiveMode.OWNER_REDUCE else 0
        drain_cycles = 1500 + math.ceil(out_b / bpc) + drain_extra
        span_cycles = (
            (groups - 1 + phase_a + phase_b) * group_cycles + group_cycles + drain_cycles
        )
        cal_interval_cycles = lead_cycles + span_cycles + 2
        tb_cal_cycles = max(0, lead_cycles + span_cycles - 6)
        start_rel = max(0, lead_cycles - 6)

        clk_ps = self.pcie.core_clock_period_ps
        burst_service_ps = (clk_ps * 17) // 4
        rx_clks = self.frame_beats
        pipe_clks = 8
        chunk_fold_clks = 40

        dma_busy_ps = 0
        total_bursts = 0
        for g in range(groups):
            if mode == ScheduledCollectiveMode.FULL_ALLREDUCE:
                p_start = start_rel + (g + phase_a + phase_b) * group_cycles
                for ch in range(4):
                    ch_ready = (
                        p_start
                        + (slots - 4 + ch) * slot_cycles
                        + self.wire_flight_cycles
                        + rx_clks
                        + pipe_clks
                    )
                    for bi in range(16):
                        arr_ps = (ch_ready + ch * 64 + bi * 4) * clk_ps
                        dma_busy_ps = max(dma_busy_ps, arr_ps) + burst_service_ps
                        total_bursts += 1
            elif mode == ScheduledCollectiveMode.OWNER_REDUCE:
                p_start = start_rel + (g + phase_a) * group_cycles
                fold_free_c = 0
                for ch in range(4):
                    rx_done = (
                        p_start
                        + (slots - 4 + ch) * slot_cycles
                        + self.wire_flight_cycles
                        + rx_clks
                        + pipe_clks
                        + 99
                    )
                    fold_done = max(fold_free_c, rx_done) + chunk_fold_clks
                    fold_free_c = fold_done
                    for bi in range(4):
                        arr_ps = (fold_done + bi * 4) * clk_ps
                        dma_busy_ps = max(dma_busy_ps, arr_ps) + burst_service_ps
                        total_bursts += 1
            elif mode == ScheduledCollectiveMode.GROUP_TRANSPOSE:
                p_start = start_rel + g * group_cycles
                ready_c = (
                    p_start
                    + (slots - 1) * slot_cycles
                    + self.wire_flight_cycles
                    + rx_clks
                    + pipe_clks
                    + 38
                )
                for bi in range(out_b // 256):
                    arr_ps = (ready_c + bi * 4) * clk_ps
                    dma_busy_ps = max(dma_busy_ps, arr_ps) + burst_service_ps
                    total_bursts += 1
            else:
                p_start = start_rel + g * group_cycles
                for sl in range(slots):
                    ready_c = (
                        p_start
                        + sl * slot_cycles
                        + self.wire_flight_cycles
                        + rx_clks
                        + pipe_clks
                        + 53
                    )
                    for bi in range(4):
                        arr_ps = (ready_c + bi * 4) * clk_ps
                        dma_busy_ps = max(dma_busy_ps, arr_ps) + burst_service_ps
                        total_bursts += 1

        stamp_cycles = 34 if dual else 6
        dma_completion_ps = dma_busy_ps + stamp_cycles * clk_ps
        dma_completion_cycles = (dma_completion_ps + clk_ps // 2) // clk_ps

        if dual:
            even_b = (total_bursts + 1) // 2
            odd_b = total_bursts // 2
            ep0_lines = even_b * 4 + 1
            ep1_lines = odd_b * 4 + 1
        else:
            ep0_lines = total_bursts * 4 + 1
            ep1_lines = 0

        tx_frames_grp = (2 * slots) if mode == ScheduledCollectiveMode.FULL_ALLREDUCE else slots
        backlog = min(self.port_buffer_bytes, slots * (self.frame_beats * 64))

        return ScheduledCollectiveOpEstimate(
            mode=mode,
            rows=rows,
            dual_pcie_endpoints=dual,
            groups=groups,
            slots_per_group=slots,
            slot_cycles=slot_cycles,
            group_cycles=group_cycles,
            lead_cycles=lead_cycles,
            drain_cycles=drain_cycles,
            span_cycles=span_cycles,
            calendar_interval_cycles=cal_interval_cycles,
            tb_calendar_cycles=tb_cal_cycles,
            dma_completion_cycles=dma_completion_cycles,
            calendar_interval_ps=cal_interval_cycles * clk_ps,
            dma_completion_ps=dma_completion_ps,
            input_bytes_per_rank=groups * in_b,
            output_bytes_per_rank=groups * out_b,
            wire_frames_tx_per_rank=groups * tx_frames_grp,
            ep0_write_lines=ep0_lines,
            ep1_write_lines=ep1_lines,
            ep0_stamps=1,
            ep1_stamps=1 if dual else 0,
            peak_switch_backlog_bytes=backlog,
        )

    def simulate_duplex_collective_op(
        self,
        mode: ScheduledCollectiveMode,
        rows: int,
        duplex: DuplexBarClockDriftConfig = DuplexBarClockDriftConfig(),
    ) -> ScheduledCollectiveOpEstimate:
        """Simulate full-duplex BAR read-under-write + multi-oscillator drift op."""
        mode = ScheduledCollectiveMode(mode)
        if rows < self.ranks or rows > 1024:
            raise ValueError("rows out of supported collective range")
        row_quantum = 4 if mode == ScheduledCollectiveMode.FULL_ALLREDUCE else self.ranks
        if (rows % row_quantum) != 0 or (rows % 8) != 0:
            raise ValueError("rows must align to collective group quantum")

        dual = self.pcie.dual_pcie_endpoints
        bpc = 64 if dual else 32
        peers = self.ranks - 1
        clk_ps = self.pcie.core_clock_period_ps
        flight = math.ceil((duplex.flight_ns * 1000) / clk_ps)
        guard = max(1, math.ceil((duplex.guard_ns * 1000) / clk_ps))

        if mode == ScheduledCollectiveMode.FULL_ALLREDUCE:
            slots, in_b, out_b = 4 * peers, 16384, 16384
            src_rows, free_slots = rows, 12
        elif mode == ScheduledCollectiveMode.GROUP_TRANSPOSE:
            slots, in_b, out_b = peers, 8192, 8192
            src_rows, free_slots = math.ceil(rows / 4), 7
        elif mode == ScheduledCollectiveMode.OWNER_MULTICAST:
            slots, in_b, out_b = 4 * self.ranks, 4096, 4096 * self.ranks
            src_rows, free_slots = math.ceil(rows / self.ranks), 4
        else:
            slots, in_b, out_b = 4 * peers, 4096 * self.ranks, 4096
            src_rows, free_slots = rows, 24

        groups = rows // row_quantum
        src_bytes = src_rows * 4096
        ring_cap = duplex.source_ring_bytes
        if mode == ScheduledCollectiveMode.GROUP_TRANSPOSE:
            min_slot = self.frame_beats + 4
        elif mode == ScheduledCollectiveMode.OWNER_MULTICAST and rows > 64:
            min_slot = self.frame_beats + 1
        else:
            min_slot = self.frame_beats

        rate_bytes = out_b if dual else max(in_b, out_b)
        slot_cycles = max(min_slot, math.ceil(rate_bytes / (slots * bpc)))

        need_fill = 0
        if src_bytes > ring_cap and groups > 1:
            total_prev = (groups - 1) * slots
            eff_slots = max(1, total_prev - free_slots)
            over_bpc = (
                duplex.mode1_overflow_bpc
                if mode == ScheduledCollectiveMode.GROUP_TRANSPOSE
                else duplex.read_under_write_bpc
            )
            over_tlb = (
                duplex.mode1_overflow_tlb_cycles
                if mode == ScheduledCollectiveMode.GROUP_TRANSPOSE
                else 0
            )
            need_clks = (
                math.ceil((src_bytes - ring_cap) / over_bpc)
                + duplex.read_rtt_cycles
                + over_tlb
            )
            slot_cycles = max(slot_cycles, math.ceil(need_clks / eff_slots))
            need_fill = duplex.read_rtt_cycles + math.ceil(ring_cap / duplex.pre_read_bpc)

        group_cycles = slots * slot_cycles
        intra_drift = math.ceil(
            (duplex.session_horizon_cycles * duplex.intra_domain_drift_milli_ppm)
            / 1_000_000_000
        )
        cross_drift = math.ceil(
            (duplex.session_horizon_cycles * duplex.cross_domain_drift_milli_ppm)
            / 1_000_000_000
        )
        skew_m3 = intra_drift + duplex.t0_skew_cycles

        phase_a = 0
        phase_b = 0
        if mode == ScheduledCollectiveMode.FULL_ALLREDUCE:
            need_a = (skew_m3 + 70) + flight + 320
            need_b = (cross_drift + duplex.t0_skew_cycles + 88) + flight + 320
            phase_a = max(1, math.ceil(max(1, need_a - slot_cycles) / group_cycles))
            phase_b = max(1, math.ceil(max(1, need_b - slot_cycles) / group_cycles))
        elif mode == ScheduledCollectiveMode.OWNER_REDUCE:
            need_a3 = skew_m3 + flight + 480
            phase_a = min(3, max(1, math.ceil(max(1, need_a3 - slot_cycles) / group_cycles)))
            span_slots = 3 * slots + 1
            if phase_a == 3 and span_slots * slot_cycles < need_a3:
                slot_cycles = math.ceil(need_a3 / span_slots)
                group_cycles = slots * slot_cycles

        read_bpc = duplex.read_under_write_bpc
        need_tick0 = duplex.pre_rtt_cycles + math.ceil(in_b / (48 if dual else 24))
        end_sub = (groups - 1) * group_cycles
        rd_all = math.ceil(src_bytes / read_bpc)
        need_end = duplex.read_rtt_cycles + max(0, rd_all - end_sub)
        g_cap_n = min(groups, ring_cap // in_b)
        need_cap = 0
        if g_cap_n > 0:
            cap_sub = (g_cap_n - 1) * group_cycles
            rd_cap = math.ceil((g_cap_n * in_b) / read_bpc)
            need_cap = duplex.read_rtt_cycles + max(0, rd_cap - cap_sub)

        lead_cycles = max(
            flight + math.ceil(in_b / bpc),
            need_tick0,
            need_fill,
            need_end,
            need_cap,
        )
        wrfence_dual = 0
        if dual:
            scaled_wrfence_drift = math.ceil(
                (duplex.wrfence_horizon_drift_cycles * duplex.session_horizon_cycles)
                / duplex.reference_horizon_cycles
            )
            wrfence_dual = duplex.wrfence_base_cycles[int(mode)] + scaled_wrfence_drift

        drain_extra = 160 if mode == ScheduledCollectiveMode.OWNER_REDUCE else 0
        drain_cycles = 2 * flight + math.ceil(out_b / bpc) + wrfence_dual + guard + drain_extra
        span_cycles = (
            (groups - 1 + phase_a + phase_b) * group_cycles + group_cycles + drain_cycles
        )
        cal_interval_cycles = lead_cycles + span_cycles + 2
        tb_cal_cycles = max(0, lead_cycles + span_cycles - 6)
        base_dma = self.simulate_collective_op(mode, rows)

        return ScheduledCollectiveOpEstimate(
            mode=mode,
            rows=rows,
            dual_pcie_endpoints=dual,
            groups=groups,
            slots_per_group=slots,
            slot_cycles=slot_cycles,
            group_cycles=group_cycles,
            lead_cycles=lead_cycles,
            drain_cycles=drain_cycles,
            span_cycles=span_cycles,
            calendar_interval_cycles=cal_interval_cycles,
            tb_calendar_cycles=tb_cal_cycles,
            dma_completion_cycles=base_dma.dma_completion_cycles,
            calendar_interval_ps=cal_interval_cycles * clk_ps,
            dma_completion_ps=base_dma.dma_completion_ps,
            input_bytes_per_rank=base_dma.input_bytes_per_rank,
            output_bytes_per_rank=base_dma.output_bytes_per_rank,
            wire_frames_tx_per_rank=base_dma.wire_frames_tx_per_rank,
            ep0_write_lines=base_dma.ep0_write_lines,
            ep1_write_lines=base_dma.ep1_write_lines,
            ep0_stamps=base_dma.ep0_stamps,
            ep1_stamps=base_dma.ep1_stamps,
            peak_switch_backlog_bytes=base_dma.peak_switch_backlog_bytes,
            tail_amplification_ppm=1_000_000,
        )

    def simulate_dual_pipe_rx_mux(
        self,
        pipe_a_frames: int,
        pipe_b_frames: int,
        *,
        disjoint_peer_banks: bool = True,
    ) -> DualPipeRxMuxEstimate:
        """Simulate concurrent packet-beat drain across 1 or 2 512-bit RX pipes."""
        if pipe_a_frames < 0 or pipe_b_frames < 0 or (pipe_a_frames + pipe_b_frames) == 0:
            raise ValueError("frame counts must be nonnegative and not both zero")
        payload_beats_frame = self.frame_beats - 1
        total_frames = pipe_a_frames + pipe_b_frames
        collisions = 0
        if self.rx_pipes == 1:
            elapsed_cycles = total_frames * self.frame_beats
        else:
            elapsed_cycles = max(pipe_a_frames, pipe_b_frames) * self.frame_beats
            if not disjoint_peer_banks:
                collisions = min(pipe_a_frames, pipe_b_frames) * payload_beats_frame
                elapsed_cycles += collisions
        placed_beats = total_frames * payload_beats_frame
        payload_bytes = placed_beats * 64
        elapsed_ps = elapsed_cycles * self.pcie.core_clock_period_ps
        milli_gbps = (payload_bytes * 1_000_000) // elapsed_ps if elapsed_ps > 0 else 0
        return DualPipeRxMuxEstimate(
            elapsed_cycles=elapsed_cycles,
            elapsed_ps=elapsed_ps,
            placed_payload_beats=placed_beats,
            payload_bytes=payload_bytes,
            effective_payload_gbps_milli=milli_gbps,
            bank_write_collisions=collisions,
        )

    def simulate_l7_nullnet_collective(
        self,
        mode: ScheduledCollectiveMode,
        payload_bytes_per_rank: int,
    ) -> L7NullNetCollectiveEstimate:
        """Simulate schedule-driven L7 packetized null-network collective for N ranks."""
        mode = ScheduledCollectiveMode(mode)
        if payload_bytes_per_rank <= 0:
            raise ValueError("payload_bytes_per_rank must be positive")
        payload_per_frame = (self.frame_beats - 1) * 64
        frame_bytes = self.frame_beats * 64
        peers = self.ranks - 1

        if mode == ScheduledCollectiveMode.FULL_ALLREDUCE:
            tx_payload = math.ceil(payload_bytes_per_rank * 2 * peers / self.ranks)
        else:
            tx_payload = math.ceil(payload_bytes_per_rank * peers / self.ranks)

        frames = max(peers, math.ceil(tx_payload / payload_per_frame))
        wire_bytes = frames * frame_bytes
        agg_bps_mhz = max(1, (self.lanes_per_rank * self.lane_rate_bps) // 1_000_000)
        serialization_ps = math.ceil((wire_bytes * 8_000_000) / agg_bps_mhz)

        dma_bpc = 64 if self.pcie.dual_pcie_endpoints else 32
        dma_cycles = math.ceil(payload_bytes_per_rank / dma_bpc) + 34
        pcie_dma_ps = dma_cycles * self.pcie.core_clock_period_ps
        propagation_ps = self.calendar_flight_cycles * self.pcie.core_clock_period_ps
        first_frame_ps = math.ceil((frame_bytes * 8_000_000) / agg_bps_mhz)
        completion_ps = propagation_ps + first_frame_ps + max(serialization_ps, pcie_dma_ps)
        dwnd_bytes = min(self.port_buffer_bytes, peers * frame_bytes)

        return L7NullNetCollectiveEstimate(
            ranks=self.ranks,
            mode=mode,
            payload_bytes_per_rank=payload_bytes_per_rank,
            wire_bytes_per_rank=wire_bytes,
            frame_count_per_rank=frames,
            serialization_ps=serialization_ps,
            pcie_dma_ps=pcie_dma_ps,
            propagation_ps=propagation_ps,
            completion_ps=completion_ps,
            pacing_window_bytes=dwnd_bytes,
            zero_drop_guaranteed=(dwnd_bytes <= self.port_buffer_bytes),
        )


@dataclass(frozen=True, kw_only=True)
class StageDescriptor:
    """Single stage compute + collective slice on one GPU command queue."""

    pre_collective_compute_ps: int
    overlap_local_compute_ps: int
    collective_wire_ps: int


@dataclass(frozen=True, kw_only=True)
class SelectiveStageDescriptor:
    """Stage-selective sub-cohort ping-pong or unified-pass stage slice.

    Mirrors ``simllm_sched_selective_stage_desc`` in
    ``scheduled_collective_cmodel.h``.
    """

    stage_subcohort_count: int
    collective_ops_per_subcohort: int
    pre_collective_compute_ps: int
    overlap_local_compute_ps: int
    collective_wire_ps: int


@dataclass(frozen=True, kw_only=True)
class SelectiveStageOverlapResult:
    """Result of ``simulate_selective_stage_resequenced_queue``."""

    total_period_ps: int
    total_compute_ps: int
    raw_collective_ps: int
    amplified_collective_ps: int
    exposed_collective_ps: int
    hidden_collective_ps: int
    total_collective_ops: int
    fits_reserve_table: bool
    overlap_efficiency_ppm: int


@dataclass(frozen=True, kw_only=True)
class StageOverlapEvaluation:
    """Summary of one single-queue stage-resequenced overlap schedule."""

    schedule_name: str
    ranks: int
    subcohort_rows: tuple[int, ...]
    total_period_ps: int
    total_compute_ps: int
    moe_duplication_penalty_ps: int
    raw_collective_ps: int
    amplified_collective_ps: int
    exposed_collective_ps: int
    hidden_collective_ps: int
    overlap_efficiency: float
    napkin_floor_ms: float
    napkin_utilization_pct: float

    @property
    def total_period_ms(self) -> float:
        return self.total_period_ps / 1e9

    @property
    def total_compute_ms(self) -> float:
        return self.total_compute_ps / 1e9

    @property
    def exposed_collective_ms(self) -> float:
        return self.exposed_collective_ps / 1e9


@dataclass(frozen=True, kw_only=True)
class TailFreeKernelProfile:
    """Decoupled tail-free GPU kernel timing profile scalable across rank counts.

    Stores tail-free stage-family durations (in milliseconds) at a reference
    rank count ``reference_ranks`` under replicated hyper-connections, and
    projects tail-free compute durations for owner-sharded hyper-connections or
    higher rank counts (8, 16, 32, 64 ranks) via exact byte/FLOP ratios.
    """

    reference_ranks: int = 8
    gdn_ms: float = 0.0
    sparse_attn_ms: float = 0.0
    moe_ms: float = 0.0
    head_ms: float = 0.0
    mtp_ms: float = 0.0
    replicated_hc_share_of_trunk: float = 0.16

    def total_reference_ms(self) -> float:
        return self.gdn_ms + self.sparse_attn_ms + self.moe_ms + self.head_ms + self.mtp_ms

    def scale_to_ranks(
        self,
        cfg: Qwen4HybridConfig,
        *,
        target_ranks: int,
        writer_requests: int,
        mtp_draft_k: int,
        reader_rows: int,
        context_tokens: int,
        owner_sharded_hc: bool,
        per_rank_gpu: GpuSpec = V100_STREAM_HMMA_FP16,
    ) -> float:
        """Project tail-free GPU compute ms at ``target_ranks``."""
        ref_roof = analyze_qwen4_stage_roofline(
            cfg,
            ranks=self.reference_ranks,
            writer_requests=writer_requests,
            mtp_draft_k=mtp_draft_k,
            reader_rows=reader_rows,
            context_tokens=context_tokens,
            owner_sharded_hc=False,
            per_rank_gpu=per_rank_gpu,
        )
        tgt_roof = analyze_qwen4_stage_roofline(
            cfg,
            ranks=target_ranks,
            writer_requests=writer_requests,
            mtp_draft_k=mtp_draft_k,
            reader_rows=reader_rows,
            context_tokens=context_tokens,
            owner_sharded_hc=owner_sharded_hc,
            per_rank_gpu=per_rank_gpu,
        )
        if self.total_reference_ms() <= 0.0:
            return tgt_roof.napkin_floor_ms
        ratio = tgt_roof.napkin_floor_ms / max(1e-9, ref_roof.napkin_floor_ms)
        # Fixed per-kernel pipeline launch/drain overhead floor (~1.15 ms across 80+ stages)
        fixed_floor_ms = 1.15 * (1.0 - self.reference_ranks / float(max(self.reference_ranks, target_ranks)))
        return self.total_reference_ms() * ratio + fixed_floor_ms


def simulate_stage_resequenced_queue(
    stages: tuple[StageDescriptor, ...],
    *,
    subcohort_count: int = 1,
    tail_amplification_ppm: int = 1_000_000,
    sm_contention_ppm: int = 0,
) -> tuple[int, int, int, int, int, int]:
    """Mirror ``simulateStageResequencedSchedule`` in integer picoseconds."""
    if not stages:
        raise ValueError("stages must be non-empty")
    if subcohort_count < 1 or subcohort_count > 64:
        raise ValueError("subcohort_count must lie in 1..64")
    if tail_amplification_ppm < 1_000_000:
        raise ValueError("tail_amplification_ppm must be >= 1_000_000")
    if sm_contention_ppm < 0 or sm_contention_ppm >= 1_000_000:
        raise ValueError("sm_contention_ppm must lie in 0..999_999")

    def _scale(val: int, ppm: int) -> int:
        return (val * ppm + 999_999) // 1_000_000

    gpu_cursor = 0
    net_cursor = 0
    ready = [0] * subcohort_count
    total_compute = 0
    raw_coll = 0
    amp_coll = 0

    for st in stages:
        for s in range(subcohort_count):
            start_ps = max(gpu_cursor, ready[s])
            pre_ps = st.pre_collective_compute_ps
            if sm_contention_ppm > 0 and net_cursor > start_ps:
                ov = min(pre_ps, net_cursor - start_ps)
                pre_ps += _scale(ov, sm_contention_ppm)
            kick_ps = start_ps + pre_ps
            total_compute += pre_ps

            amp_w = _scale(st.collective_wire_ps, tail_amplification_ppm)
            raw_coll += st.collective_wire_ps
            amp_coll += amp_w

            wire_finish = kick_ps
            if amp_w > 0:
                net_start = max(net_cursor, kick_ps)
                wire_finish = net_start + amp_w
                net_cursor = wire_finish

            loc_ps = st.overlap_local_compute_ps
            if sm_contention_ppm > 0 and loc_ps > 0 and net_cursor > kick_ps:
                ov = min(loc_ps, net_cursor - kick_ps)
                loc_ps += _scale(ov, sm_contention_ppm)
            gpu_cursor = kick_ps + loc_ps
            total_compute += loc_ps
            ready[s] = max(gpu_cursor, wire_finish)

    total_period = max([gpu_cursor, *ready])
    exposed = max(0, total_period - total_compute)
    hidden = max(0, amp_coll - exposed)
    return total_period, total_compute, raw_coll, amp_coll, exposed, hidden


def simulate_selective_stage_resequenced_queue(
    stages: tuple[SelectiveStageDescriptor, ...],
    *,
    max_subcohorts: int = 2,
    reserve_table_capacity: int = 512,
    tail_amplification_ppm: int = 1_000_000,
    sm_contention_ppm: int = 0,
) -> SelectiveStageOverlapResult:
    """Mirror ``simulateSelectiveStageResequencedSchedule`` in integer picoseconds."""
    if not stages:
        raise ValueError("stages must be non-empty")
    if max_subcohorts < 1 or max_subcohorts > 64:
        raise ValueError("max_subcohorts must lie in 1..64")
    if reserve_table_capacity <= 0:
        raise ValueError("reserve_table_capacity must be positive")
    if tail_amplification_ppm < 1_000_000:
        raise ValueError("tail_amplification_ppm must be >= 1_000_000")
    if sm_contention_ppm < 0 or sm_contention_ppm >= 1_000_000:
        raise ValueError("sm_contention_ppm must lie in 0..999_999")

    def _scale(val: int, ppm: int) -> int:
        return (val * ppm + 999_999) // 1_000_000

    gpu_cursor = 0
    net_cursor = 0
    ready = [0] * max_subcohorts
    total_compute = 0
    raw_coll = 0
    amp_coll = 0
    total_ops = 0

    for st in stages:
        if st.stage_subcohort_count not in (1, max_subcohorts):
            raise ValueError("stage_subcohort_count must be 1 or max_subcohorts")
        if st.stage_subcohort_count == 1:
            start_ps = max([gpu_cursor, *ready])
            pre_ps = st.pre_collective_compute_ps
            if sm_contention_ppm > 0 and net_cursor > start_ps:
                pre_ps += _scale(min(pre_ps, net_cursor - start_ps), sm_contention_ppm)
            kick_ps = start_ps + pre_ps
            total_compute += pre_ps

            amp_w = _scale(st.collective_wire_ps, tail_amplification_ppm)
            raw_coll += st.collective_wire_ps
            amp_coll += amp_w
            total_ops += st.collective_ops_per_subcohort

            wire_finish = kick_ps
            if amp_w > 0:
                wire_finish = max(net_cursor, kick_ps) + amp_w
                net_cursor = wire_finish

            loc_ps = st.overlap_local_compute_ps
            if sm_contention_ppm > 0 and loc_ps > 0 and net_cursor > kick_ps:
                loc_ps += _scale(min(loc_ps, net_cursor - kick_ps), sm_contention_ppm)
            gpu_cursor = kick_ps + loc_ps
            total_compute += loc_ps
            done_ps = max(gpu_cursor, wire_finish)
            for idx in range(max_subcohorts):
                ready[idx] = done_ps
        else:
            for s in range(max_subcohorts):
                start_ps = max(gpu_cursor, ready[s])
                pre_ps = st.pre_collective_compute_ps
                if sm_contention_ppm > 0 and net_cursor > start_ps:
                    pre_ps += _scale(min(pre_ps, net_cursor - start_ps), sm_contention_ppm)
                kick_ps = start_ps + pre_ps
                total_compute += pre_ps

                amp_w = _scale(st.collective_wire_ps, tail_amplification_ppm)
                raw_coll += st.collective_wire_ps
                amp_coll += amp_w
                total_ops += st.collective_ops_per_subcohort

                wire_finish = kick_ps
                if amp_w > 0:
                    wire_finish = max(net_cursor, kick_ps) + amp_w
                    net_cursor = wire_finish

                loc_ps = st.overlap_local_compute_ps if (s + 1 == max_subcohorts) else 0
                if sm_contention_ppm > 0 and loc_ps > 0 and net_cursor > kick_ps:
                    loc_ps += _scale(min(loc_ps, net_cursor - kick_ps), sm_contention_ppm)
                gpu_cursor = kick_ps + loc_ps
                total_compute += loc_ps
                ready[s] = max(gpu_cursor, wire_finish)

    total_period = max([gpu_cursor, *ready])
    exposed = max(0, total_period - total_compute)
    hidden = max(0, amp_coll - exposed)
    eff_ppm = (hidden * 1_000_000) // amp_coll if amp_coll > 0 else 1_000_000
    return SelectiveStageOverlapResult(
        total_period_ps=total_period,
        total_compute_ps=total_compute,
        raw_collective_ps=raw_coll,
        amplified_collective_ps=amp_coll,
        exposed_collective_ps=exposed,
        hidden_collective_ps=hidden,
        total_collective_ops=total_ops,
        fits_reserve_table=(total_ops <= reserve_table_capacity),
        overlap_efficiency_ppm=eff_ppm,
    )


class StageResequencedSingleQueuePlanner:
    """Compare single-queue stage-resequenced schedules against roofline bounds."""

    def __init__(
        self,
        model_cfg: Qwen4HybridConfig,
        *,
        network: PacketizedL7NullNetwork,
        per_rank_gpu: GpuSpec = V100_STREAM_HMMA_FP16,
    ) -> None:
        self.model_cfg = model_cfg
        self.network = network
        self.per_rank_gpu = per_rank_gpu

    def _trunk_collective_ps(self, rows: int, *, owner_sharded_hc: bool) -> int:
        """Total 40-layer trunk collective wire+DMA ps for ``rows`` aligned rows."""
        aligned_rows = max(self.network.ranks, int(math.ceil(rows / 8.0) * 8))
        if self.network.ranks == 8:
            t_full = self.network.simulate_collective_op(
                ScheduledCollectiveMode.FULL_ALLREDUCE, aligned_rows
            ).dma_completion_ps
            t_trans = self.network.simulate_collective_op(
                ScheduledCollectiveMode.GROUP_TRANSPOSE, aligned_rows
            ).dma_completion_ps
            t_multi = self.network.simulate_collective_op(
                ScheduledCollectiveMode.OWNER_MULTICAST, aligned_rows
            ).dma_completion_ps
            t_owner = self.network.simulate_collective_op(
                ScheduledCollectiveMode.OWNER_REDUCE, aligned_rows
            ).dma_completion_ps
        else:
            b_row = self.model_cfg.hidden_size * self.model_cfg.activation_bytes
            b_rank = aligned_rows * b_row
            t_full = self.network.simulate_l7_nullnet_collective(
                ScheduledCollectiveMode.FULL_ALLREDUCE, b_rank
            ).completion_ps
            t_trans = self.network.simulate_l7_nullnet_collective(
                ScheduledCollectiveMode.GROUP_TRANSPOSE, b_rank // 4
            ).completion_ps
            t_multi = self.network.simulate_l7_nullnet_collective(
                ScheduledCollectiveMode.OWNER_MULTICAST, b_rank
            ).completion_ps
            t_owner = self.network.simulate_l7_nullnet_collective(
                ScheduledCollectiveMode.OWNER_REDUCE, b_rank
            ).completion_ps

        if not owner_sharded_hc:
            # 120 stripes: 40 x (TRANS + MULTI) + 40 x FULL
            return 40 * (t_trans + t_multi) + 40 * t_full
        # 159 stripes: 40 x (TRANS + MULTI) + 1 x FULL + 39 x (OWNER + MULTI)
        return 40 * (t_trans + t_multi) + t_full + 39 * (t_owner + t_multi)

    def evaluate_all_schedules(
        self,
        *,
        kernel_profile: TailFreeKernelProfile,
        writer_requests: int,
        mtp_draft_k: int,
        reader_rows: int,
        context_tokens: int,
        intra_layer_overlap_fraction: float = 0.28,
        split_subcohorts: tuple[int, int] | None = None,
    ) -> tuple[StageOverlapEvaluation, ...]:
        """Evaluate non-overlapped, A/B sub-cohort, intra-layer, and conventional overlap."""
        writer_rows = writer_requests * (1 + mtp_draft_k)
        total_rows = writer_rows + reader_rows
        roof_own = analyze_qwen4_stage_roofline(
            self.model_cfg,
            ranks=self.network.ranks,
            writer_requests=writer_requests,
            mtp_draft_k=mtp_draft_k,
            reader_rows=reader_rows,
            context_tokens=context_tokens,
            owner_sharded_hc=True,
            per_rank_gpu=self.per_rank_gpu,
        )
        napkin_ms = roof_own.napkin_floor_ms

        compute_rep_ms = kernel_profile.scale_to_ranks(
            self.model_cfg,
            target_ranks=self.network.ranks,
            writer_requests=writer_requests,
            mtp_draft_k=mtp_draft_k,
            reader_rows=reader_rows,
            context_tokens=context_tokens,
            owner_sharded_hc=False,
            per_rank_gpu=self.per_rank_gpu,
        )
        compute_own_ms = kernel_profile.scale_to_ranks(
            self.model_cfg,
            target_ranks=self.network.ranks,
            writer_requests=writer_requests,
            mtp_draft_k=mtp_draft_k,
            reader_rows=reader_rows,
            context_tokens=context_tokens,
            owner_sharded_hc=True,
            per_rank_gpu=self.per_rank_gpu,
        )

        num_stages = 80
        results: list[StageOverlapEvaluation] = []

        # 1. Non-overlapped replicated HC (120-stripe topology)
        wire_rep_ps = self._trunk_collective_ps(total_rows, owner_sharded_hc=False)
        comp_rep_ps = round(compute_rep_ms * 1e9)
        st_rep = tuple(
            StageDescriptor(
                pre_collective_compute_ps=comp_rep_ps // num_stages,
                overlap_local_compute_ps=0,
                collective_wire_ps=wire_rep_ps // num_stages,
            )
            for _ in range(num_stages)
        )
        tot, cmp_ps, raw_w, amp_w, exp_w, hid_w = simulate_stage_resequenced_queue(st_rep)
        results.append(
            StageOverlapEvaluation(
                schedule_name="non_overlapped_replicated_hc",
                ranks=self.network.ranks,
                subcohort_rows=(total_rows,),
                total_period_ps=tot,
                total_compute_ps=cmp_ps,
                moe_duplication_penalty_ps=0,
                raw_collective_ps=raw_w,
                amplified_collective_ps=amp_w,
                exposed_collective_ps=exp_w,
                hidden_collective_ps=hid_w,
                overlap_efficiency=(hid_w / amp_w) if amp_w > 0 else 1.0,
                napkin_floor_ms=napkin_ms,
                napkin_utilization_pct=min(100.0, napkin_ms / (tot / 1e9) * 100.0),
            )
        )

        # 2. Non-overlapped owner-sharded HC (159-stripe topology)
        wire_own_ps = self._trunk_collective_ps(total_rows, owner_sharded_hc=True)
        comp_own_ps = round(compute_own_ms * 1e9)
        st_own = tuple(
            StageDescriptor(
                pre_collective_compute_ps=comp_own_ps // num_stages,
                overlap_local_compute_ps=0,
                collective_wire_ps=wire_own_ps // num_stages,
            )
            for _ in range(num_stages)
        )
        tot, cmp_ps, raw_w, amp_w, exp_w, hid_w = simulate_stage_resequenced_queue(st_own)
        results.append(
            StageOverlapEvaluation(
                schedule_name="non_overlapped_owner_hc",
                ranks=self.network.ranks,
                subcohort_rows=(total_rows,),
                total_period_ps=tot,
                total_compute_ps=cmp_ps,
                moe_duplication_penalty_ps=0,
                raw_collective_ps=raw_w,
                amplified_collective_ps=amp_w,
                exposed_collective_ps=exp_w,
                hidden_collective_ps=hid_w,
                overlap_efficiency=(hid_w / amp_w) if amp_w > 0 else 1.0,
                napkin_floor_ms=napkin_ms,
                napkin_utilization_pct=min(100.0, napkin_ms / (tot / 1e9) * 100.0),
            )
        )

        # 3. 2-Subcohort (A/B) single-queue stage-resequenced overlap (charging MoE union weight duplication!)
        if split_subcohorts is None:
            if writer_rows >= 8 and reader_rows >= 8 and (writer_rows % 8 == 0) and (reader_rows % 8 == 0):
                split_subcohorts = (writer_rows, reader_rows)
            else:
                aligned_total = max(16, int(math.ceil(total_rows / 16.0) * 16))
                split_subcohorts = (aligned_total // 2, aligned_total // 2)

        dup_bytes = qwen4_moe_split_duplication_bytes_per_rank(
            self.model_cfg,
            ranks=self.network.ranks,
            subcohort_rows=split_subcohorts,
        )
        # Sustained MoE HBM read service penalty for duplicated active-expert weights:
        dup_penalty_ps = round((dup_bytes / self.per_rank_gpu.mem_bandwidth) * 1e12)
        per_sub_comp_ps = (comp_own_ps + dup_penalty_ps) // 2
        wire_sub_ps = (
            self._trunk_collective_ps(split_subcohorts[0], owner_sharded_hc=True)
            + self._trunk_collective_ps(split_subcohorts[1], owner_sharded_hc=True)
        ) // 2
        st_ab = tuple(
            StageDescriptor(
                pre_collective_compute_ps=per_sub_comp_ps // num_stages,
                overlap_local_compute_ps=0,
                collective_wire_ps=wire_sub_ps // num_stages,
            )
            for _ in range(num_stages)
        )
        tot, cmp_ps, raw_w, amp_w, exp_w, hid_w = simulate_stage_resequenced_queue(
            st_ab, subcohort_count=2, tail_amplification_ppm=1_000_000, sm_contention_ppm=0
        )
        results.append(
            StageOverlapEvaluation(
                schedule_name="two_subcohort_stage_overlap",
                ranks=self.network.ranks,
                subcohort_rows=split_subcohorts,
                total_period_ps=tot,
                total_compute_ps=cmp_ps,
                moe_duplication_penalty_ps=dup_penalty_ps,
                raw_collective_ps=raw_w,
                amplified_collective_ps=amp_w,
                exposed_collective_ps=exp_w,
                hidden_collective_ps=hid_w,
                overlap_efficiency=(hid_w / amp_w) if amp_w > 0 else 1.0,
                napkin_floor_ms=napkin_ms,
                napkin_utilization_pct=min(100.0, napkin_ms / (tot / 1e9) * 100.0),
            )
        )

        # 4. Zero-duplication intra-layer single-queue stage overlap (0 extra MoE bytes!)
        ov_frac = max(0.0, min(0.85, intra_layer_overlap_fraction))
        stage_comp = comp_own_ps // num_stages
        local_ov = round(stage_comp * ov_frac)
        pre_ov = stage_comp - local_ov
        st_intra = tuple(
            StageDescriptor(
                pre_collective_compute_ps=pre_ov,
                overlap_local_compute_ps=local_ov,
                collective_wire_ps=wire_own_ps // num_stages,
            )
            for _ in range(num_stages)
        )
        tot, cmp_ps, raw_w, amp_w, exp_w, hid_w = simulate_stage_resequenced_queue(
            st_intra, subcohort_count=1, tail_amplification_ppm=1_000_000, sm_contention_ppm=0
        )
        results.append(
            StageOverlapEvaluation(
                schedule_name="intra_layer_zero_duplication_overlap",
                ranks=self.network.ranks,
                subcohort_rows=(total_rows,),
                total_period_ps=tot,
                total_compute_ps=cmp_ps,
                moe_duplication_penalty_ps=0,
                raw_collective_ps=raw_w,
                amplified_collective_ps=amp_w,
                exposed_collective_ps=exp_w,
                hidden_collective_ps=hid_w,
                overlap_efficiency=(hid_w / amp_w) if amp_w > 0 else 1.0,
                napkin_floor_ms=napkin_ms,
                napkin_utilization_pct=min(100.0, napkin_ms / (tot / 1e9) * 100.0),
            )
        )

        # 5. Conventional multi-stream tail-amplified collective overlap (for comparison)
        # Multi-rank max-of-N barrier jitter (~1.22x at 8 ranks, growing log(N)) + 8% SM contention
        conv_amp_ppm = round((1.12 + 0.035 * math.log2(self.network.ranks)) * 1_000_000)
        tot, cmp_ps, raw_w, amp_w, exp_w, hid_w = simulate_stage_resequenced_queue(
            st_ab, subcohort_count=2, tail_amplification_ppm=conv_amp_ppm, sm_contention_ppm=80_000
        )
        results.append(
            StageOverlapEvaluation(
                schedule_name="conventional_tail_amplified_overlap",
                ranks=self.network.ranks,
                subcohort_rows=split_subcohorts,
                total_period_ps=tot,
                total_compute_ps=cmp_ps,
                moe_duplication_penalty_ps=dup_penalty_ps,
                raw_collective_ps=raw_w,
                amplified_collective_ps=amp_w,
                exposed_collective_ps=exp_w,
                hidden_collective_ps=hid_w,
                overlap_efficiency=(hid_w / amp_w) if amp_w > 0 else 1.0,
                napkin_floor_ms=napkin_ms,
                napkin_utilization_pct=min(100.0, napkin_ms / (tot / 1e9) * 100.0),
            )
        )

        return tuple(results)
