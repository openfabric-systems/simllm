"""Tests for five-stage dual-endpoint PCIe host-bridge read reorder cycle model."""

from __future__ import annotations

import pytest

from simllm.compute.dual_ep_host_bridge import DualEpHostBridgeModel


def test_soft_cap_1to4_reproduces_29p70_bpc_and_request_fifo_oversubscription() -> None:
    bridge = DualEpHostBridgeModel()
    assert bridge.analytical_sustained_bpc(policy="soft_cap_1to4", rtt_clks=400) == pytest.approx(
        29.70, abs=1e-6
    )
    sim = bridge.simulate_read_stream(256, policy="soft_cap_1to4", rtt_clks=400, source_ring_rows=256)
    assert sim.sustained_bpc == pytest.approx(29.70, abs=0.15)
    assert sim.max_rreq_fifo_bursts[1] > 0


def test_bounded_capacity_9to16_reaches_300_lines_with_zero_rreq_oversubscription() -> None:
    bridge = DualEpHostBridgeModel()
    for rtt, expected in ((380, 50.53), (400, 48.00), (420, 45.71), (425, 45.18)):
        sim = bridge.simulate_read_stream(
            256,
            policy="bounded_capacity",
            rtt_clks=rtt,
            completion_duty=1.0,
            source_ring_rows=256,
        )
        assert sim.analytical_bpc == pytest.approx(expected, abs=0.02)
        assert sim.sustained_bpc == pytest.approx(expected, abs=0.65)
        assert sim.max_rreq_fifo_bursts == (0, 0)

    duty_limited = bridge.simulate_read_stream(
        256,
        policy="bounded_capacity",
        rtt_clks=400,
        completion_duty=99 / 128,
        source_ring_rows=256,
    )
    assert duty_limited.analytical_bpc == pytest.approx(37.125, abs=1e-6)
    assert duty_limited.sustained_bpc == pytest.approx(37.125, abs=0.25)
    assert max(duty_limited.max_rreq_fifo_bursts) <= 16


def test_consumer_schedule_detects_overoptimistic_rate_underflow_and_passes_at_25_bpc() -> None:
    bridge = DualEpHostBridgeModel()
    # 16 groups x 8 rows/group = 128 rows, 28 slots/group:
    # Over-optimistic 38 B/clk calendar (slot=19, lead=6384) underflows around group 10 (1-indexed tick 11):
    tight_sched = tuple(
        (6384 + g * (28 * 19) + 21 * 19, 6384 + (g + 1) * (28 * 19), (g + 1) * 8)
        for g in range(16)
    )
    fail_res = bridge.simulate_read_stream(
        128,
        policy="soft_cap_1to4",
        rtt_clks=400,
        source_ring_rows=64,
        consumer_schedule=tight_sched,
    )
    assert fail_res.first_underflow_group == 10
    assert fail_res.min_consumer_margin_clks < 0

    # Safe 25 B/clk calendar (slot=28, lead=9592) passes all 16 groups with positive margin:
    safe_sched = tuple(
        (9592 + g * (28 * 28) + 21 * 28, 9592 + (g + 1) * (28 * 28), (g + 1) * 8)
        for g in range(16)
    )
    ok_res = bridge.simulate_read_stream(
        128,
        policy="soft_cap_1to4",
        rtt_clks=400,
        source_ring_rows=64,
        consumer_schedule=safe_sched,
    )
    assert ok_res.first_underflow_group is None
    assert ok_res.min_consumer_margin_clks > 0
