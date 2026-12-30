"""Five-stage cycle-level dual-endpoint PCIe host-bridge read reorder model.

Mirrors ``simllm_dual_ep_bridge_config`` and ``simulateDualEpHostBridge`` in
``simllm/backends/rnic/include/simllm/rnic/scheduled_collective_cmodel.h``,
separately tracking:

1. Request-allocated outstanding lines per PCIe endpoint;
2. Read requests queued in per-endpoint ``rreq_fifo`` buffers;
3. Active completion-data (``CplD``) payload occupancy bounded by each
   endpoint's physical credit pool;
4. Shared reorder-buffer (``ROB``) occupancy and ordered burst retirement;
5. Shared 1-line-per-clock completion return multiplexer.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DualEpBridgeSimResult:
    """Cycle-level outcome of one multi-row dual-endpoint PCIe BAR read stream."""

    policy: str
    rtt_clks: int
    sustained_bpc: float
    analytical_bpc: float
    first_row_ready_clk: int
    last_row_ready_clk: int
    max_rreq_fifo_bursts: tuple[int, int]
    max_cpl_inflight_lines: tuple[int, int]
    first_underflow_group: int | None
    min_consumer_margin_clks: int


@dataclass(frozen=True)
class DualEpHostBridgeModel:
    """Cycle-level dual-endpoint PCIe BAR read host-bridge and ROB model."""

    line_bytes: int = 64
    burst_lines: int = 4
    src_open_bursts: tuple[int, int] = (124, 124)
    rob_lines: int = 512
    ordq_bursts: int = 128
    rreq_fifo_entries: tuple[int, int] = (512, 512)
    cpl_data_bytes: tuple[int, int] = (6912, 12368)
    cpl_payload_lines: tuple[int, int] = (108, 193)
    imbalanced_soft_ep0_lines: int = 96
    imbalanced_ep_weight: tuple[int, int] = (1, 4)
    imbalanced_policy_lines: int = 240
    rtt_clks: int = 400
    completion_duty: float = 99 / 128
    calibrated_imbalanced_bpc: float = 29.70
    bounded_ep_caps: tuple[int, int] = (108, 192)
    bounded_ep_weight: tuple[int, int] = (9, 16)
    bounded_policy_lines: int = 300
    shared_return_lines_per_clk: int = 1

    def __post_init__(self) -> None:
        if self.line_bytes <= 0 or self.burst_lines <= 0 or self.rtt_clks <= 0:
            raise ValueError("line_bytes, burst_lines, and rtt_clks must be positive")
        if not (0.0 < self.completion_duty <= 1.0):
            raise ValueError("completion_duty must lie in (0, 1]")

    def analytical_sustained_bpc(
        self,
        *,
        policy: str = "soft_cap_1to4",
        rtt_clks: int | None = None,
        completion_duty: float | None = None,
    ) -> float:
        """Closed-form steady-state byte-per-clock ceiling for the selected policy."""
        t_clks = float(self.rtt_clks if rtt_clks is None else rtt_clks)
        if policy == "soft_cap_1to4":
            eta = self.completion_duty if completion_duty is None else completion_duty
            useful_lines = float(self.imbalanced_policy_lines)
        elif policy == "bounded_capacity":
            eta = 1.0 if completion_duty is None else completion_duty
            useful_lines = float(self.bounded_policy_lines)
        else:
            raise ValueError(f"unsupported policy: {policy}")
        mux_ceiling = float(self.shared_return_lines_per_clk * self.line_bytes)
        return min(mux_ceiling, (self.line_bytes * useful_lines / t_clks) * eta)

    def simulate_read_stream(
        self,
        total_rows: int,
        *,
        policy: str = "soft_cap_1to4",
        rtt_clks: int | None = None,
        completion_duty: float | None = None,
        source_ring_rows: int = 64,
        consumer_schedule: tuple[tuple[int, int, int], ...] | None = None,
    ) -> DualEpBridgeSimResult:
        """Run the 5-stage cycle-accurate dual-endpoint PCIe read bridge simulation."""
        if total_rows <= 0 or source_ring_rows <= 0:
            raise ValueError("total_rows and source_ring_rows must be positive")
        if policy not in ("soft_cap_1to4", "bounded_capacity"):
            raise ValueError(f"unsupported policy: {policy}")

        t_rtt = int(self.rtt_clks if rtt_clks is None else rtt_clks)
        eta = (
            (self.completion_duty if policy == "soft_cap_1to4" else 1.0)
            if completion_duty is None
            else float(completion_duty)
        )
        turnaround = t_rtt / eta
        b_lines = self.burst_lines
        bursts_per_row = 4096 // (self.line_bytes * b_lines)
        lines_per_row = 4096 // self.line_bytes
        total_bursts = total_rows * bursts_per_row
        max_src_open = self.src_open_bursts[0]

        ep1_aligned = (self.cpl_payload_lines[1] // b_lines) * b_lines
        eff_cpl_caps = (
            (self.imbalanced_policy_lines - ep1_aligned, ep1_aligned)
            if policy == "soft_cap_1to4"
            else self.bounded_ep_caps
        )

        outstanding = [0, 0]
        rreq_fifo: tuple[list[int], list[int]] = ([], [])
        cpl_wire: tuple[list[int], list[int]] = ([], [])
        cpl_wire_arr: tuple[list[int], list[int]] = ([], [])
        cpl_credit_rel: tuple[list[float], list[float]] = ([], [])
        cpl_ready_lines: tuple[list[int], list[int]] = ([], [])
        cpl_inflight = [0, 0]

        rob_valid_lines: list[int] = []
        rob_head_burst = 0
        rob_retire_rem = 0
        retired_lines = 0
        return_turn = 0

        issued_bursts = 0
        src_open = 0
        read_head_rows = 0
        am_busy = 0
        ep0_prefer_q = False

        row_ready_clk: dict[int, int] = {}
        first_underflow_group: int | None = None
        next_rel_idx = 0
        max_rreq = [0, 0]
        max_cpl = [0, 0]

        sched_tail = consumer_schedule[-1][1] if consumer_schedule else 0
        max_sim_clks = total_bursts * 24 + t_rtt * 12 + sched_tail + 10000

        for clk in range(max_sim_clks):
            for ep in (0, 1):
                while cpl_credit_rel[ep] and cpl_credit_rel[ep][0] <= clk + 1e-9:
                    cpl_credit_rel[ep].pop(0)
                    cpl_inflight[ep] -= b_lines
                while rreq_fifo[ep] and (cpl_inflight[ep] + b_lines <= eff_cpl_caps[ep]):
                    b_idx = rreq_fifo[ep].pop(0)
                    cpl_inflight[ep] += b_lines
                    cpl_wire[ep].append(b_idx)
                    cpl_wire_arr[ep].append(clk + t_rtt)
                    cpl_credit_rel[ep].append(clk + turnaround)
                max_rreq[ep] = max(max_rreq[ep], len(rreq_fifo[ep]))
                max_cpl[ep] = max(max_cpl[ep], cpl_inflight[ep])

                while cpl_wire_arr[ep] and cpl_wire_arr[ep][0] <= clk:
                    cpl_wire_arr[ep].pop(0)
                    b_idx = cpl_wire[ep].pop(0)
                    for _ in range(b_lines):
                        cpl_ready_lines[ep].append(b_idx)

            for _ in range(self.shared_return_lines_per_clk):
                has0 = bool(cpl_ready_lines[0])
                has1 = bool(cpl_ready_lines[1])
                if has0 or has1:
                    ret_ep = 1 if (has1 and (not has0 or return_turn == 1)) else 0
                    return_turn = 1 - ret_ep
                    b_idx = cpl_ready_lines[ret_ep].pop(0)
                    rob_valid_lines[b_idx] += 1
                    outstanding[ret_ep] -= 1

            if rob_retire_rem > 0:
                rob_retire_rem -= 1
                retired_lines += 1
                if retired_lines % lines_per_row == 0:
                    row_ready_clk[retired_lines // lines_per_row - 1] = clk
                if rob_retire_rem == 0:
                    src_open -= 1
                    rob_head_burst += 1
            if (
                rob_retire_rem == 0
                and rob_head_burst < len(rob_valid_lines)
                and rob_valid_lines[rob_head_burst] == b_lines
            ):
                rob_retire_rem = b_lines

            ready_rows = retired_lines // lines_per_row
            if consumer_schedule is not None:
                for g_idx in range(next_rel_idx, len(consumer_schedule)):
                    tap_c, end_c, need_r = consumer_schedule[g_idx]
                    if clk == tap_c and ready_rows < need_r and first_underflow_group is None:
                        first_underflow_group = g_idx
                    if clk >= end_c and ready_rows >= need_r:
                        read_head_rows = need_r
                        next_rel_idx = g_idx + 1
            else:
                read_head_rows = ready_rows

            prev_prefer = ep0_prefer_q
            if policy == "soft_cap_1to4":
                w0, w1 = self.imbalanced_ep_weight
                ep0_prefer_q = (outstanding[0] < self.imbalanced_soft_ep0_lines) and (
                    w1 * outstanding[0] < w0 * outstanding[1]
                )
                bal_room = (True, True)
            else:
                w0, w1 = self.bounded_ep_weight
                c0, c1 = self.bounded_ep_caps
                ep0_prefer_q = (w1 * outstanding[0]) < (w0 * outstanding[1])
                bal_room = (outstanding[0] < (c0 - 3), outstanding[1] < (c1 - 3))

            rq_room = (
                len(rreq_fifo[0]) + b_lines <= self.rreq_fifo_entries[0],
                len(rreq_fifo[1]) + b_lines <= self.rreq_fifo_entries[1],
            )
            avail = (rq_room[0] and bal_room[0], rq_room[1] and bal_room[1])

            if am_busy > 0:
                am_busy -= 1
            else:
                issue_row = issued_bursts // bursts_per_row
                ordq_used = len(rob_valid_lines) - rob_head_burst
                rob_used_lines = ordq_used * b_lines
                if (
                    issued_bursts < total_bursts
                    and (issue_row - read_head_rows) < source_ring_rows
                    and src_open < max_src_open
                    and (self.rob_lines - rob_used_lines) >= b_lines
                    and ordq_used < self.ordq_bursts
                    and (avail[0] or avail[1])
                ):
                    ep = 1 if not avail[0] else (0 if not avail[1] else (0 if prev_prefer else 1))
                    b_idx = len(rob_valid_lines)
                    rob_valid_lines.append(0)
                    outstanding[ep] += b_lines
                    rreq_fifo[ep].append(b_idx)
                    issued_bursts += 1
                    src_open += 1
                    am_busy = 1

            if retired_lines == total_rows * lines_per_row and (
                consumer_schedule is None or next_rel_idx == len(consumer_schedule)
            ):
                break

        min_margin = 10**9
        if consumer_schedule is not None:
            for tap_c, _, need_r in consumer_schedule:
                rdy_c = row_ready_clk.get(need_r - 1, 10**9)
                min_margin = min(min_margin, tap_c - rdy_c)

        first_c = row_ready_clk[0]
        last_c = row_ready_clk[total_rows - 1]
        span_bytes = (total_rows - 1) * 4096.0 if total_rows > 1 else 4096.0
        span_clks = max(1, last_c - first_c) if total_rows > 1 else max(1, last_c)
        return DualEpBridgeSimResult(
            policy=policy,
            rtt_clks=t_rtt,
            sustained_bpc=span_bytes / span_clks,
            analytical_bpc=self.analytical_sustained_bpc(
                policy=policy, rtt_clks=t_rtt, completion_duty=eta
            ),
            first_row_ready_clk=first_c,
            last_row_ready_clk=last_c,
            max_rreq_fifo_bursts=(max_rreq[0], max_rreq[1]),
            max_cpl_inflight_lines=(max_cpl[0], max_cpl[1]),
            first_underflow_group=first_underflow_group,
            min_consumer_margin_clks=min_margin,
        )
