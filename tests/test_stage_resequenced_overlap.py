"""Unit tests for decoupled L7 packetized null-network and stage-resequenced overlap."""

from __future__ import annotations

import pytest

from simllm.compute.qwen4_hybrid_stages import (
    analyze_qwen4_stage_roofline,
    expected_active_experts,
    qwen4_35b_a3b_config,
    qwen4_moe_split_duplication_bytes_per_rank,
)
from simllm.compute.stage_overlap import (
    DuplexBarClockDriftConfig,
    PacketizedL7NullNetwork,
    ScheduledCollectiveMode,
    SelectiveStageDescriptor,
    StageDescriptor,
    StageResequencedSingleQueuePlanner,
    StripedDualEndpointPcieConfig,
    TailFreeKernelProfile,
    balanced_duplex_bar_clock_drift_config,
    simulate_selective_stage_resequenced_queue,
    simulate_stage_resequenced_queue,
)
from simllm.compute.volta import V100_PCIE_FP16, V100_STREAM_HMMA_FP16, volta_pooled_spec

# 32 cycle-level RTL simulation golden cases: (dual_ep, mode, rows) -> (tb_cal_cyc, dma_cyc)
CYCLE_GOLDEN_32 = {
    (False, 1, 8): (2765, 1205),
    (False, 2, 8): (4170, 1745),
    (False, 0, 8): (6210, 4494),
    (False, 3, 8): (5378, 3780),
    (True, 1, 8): (2383, 1000),
    (True, 2, 8): (3114, 1248),
    (True, 0, 8): (5362, 3943),
    (True, 3, 8): (4326, 2895),
    (False, 1, 136): (6909, 5349),
    (False, 2, 136): (20554, 18129),
    (False, 0, 136): (23234, 21518),
    (False, 3, 136): (21954, 20356),
    (True, 1, 136): (4511, 3176),
    (True, 2, 136): (11818, 9952),
    (True, 0, 136): (20594, 19175),
    (True, 3, 136): (12838, 11407),
    (False, 1, 168): (7945, 6385),
    (False, 2, 168): (24650, 22225),
    (False, 0, 168): (27490, 25774),
    (False, 3, 168): (26098, 24500),
    (True, 1, 168): (5043, 3720),
    (True, 2, 168): (13994, 12128),
    (True, 0, 168): (24402, 22983),
    (True, 3, 168): (14966, 13535),
    (False, 1, 256): (10794, 9234),
    (False, 2, 256): (35914, 33489),
    (False, 0, 256): (39194, 37479),
    (False, 3, 256): (37494, 35896),
    (True, 1, 256): (6506, 5216),
    (True, 2, 256): (19978, 18113),
    (True, 0, 256): (34874, 33454),
    (True, 3, 256): (20818, 19387),
}


def test_volta_specs_preserve_legacy_and_add_stream_hmma() -> None:
    assert V100_PCIE_FP16.peak_flops == 112e12
    assert V100_PCIE_FP16.mem_bandwidth == 900e9
    assert V100_STREAM_HMMA_FP16.peak_flops == pytest.approx(82.74e12)
    assert V100_STREAM_HMMA_FP16.mem_bandwidth == pytest.approx(891.6e9)
    pooled8 = volta_pooled_spec(8)
    assert pooled8.mem_bandwidth == pytest.approx(7132.8e9)
    assert pooled8.peak_flops == pytest.approx(661.92e12)


@pytest.mark.parametrize("case_key,expected", sorted(CYCLE_GOLDEN_32.items()))
def test_packetized_l7_nullnet_matches_all_32_cycle_golden_cases(
    case_key: tuple[bool, int, int],
    expected: tuple[int, int],
) -> None:
    dual_ep, mode_int, rows = case_key
    exp_cal, exp_dma = expected
    net = PacketizedL7NullNetwork(
        ranks=8,
        pcie=StripedDualEndpointPcieConfig(dual_pcie_endpoints=dual_ep),
        wire_flight_cycles=32,
    )
    est = net.simulate_collective_op(ScheduledCollectiveMode(mode_int), rows)
    assert est.tb_calendar_cycles == exp_cal
    rel_err = abs(est.dma_completion_cycles - exp_dma) / float(exp_dma)
    assert rel_err < 0.005
    if dual_ep:
        assert est.ep0_stamps == 1 and est.ep1_stamps == 1
        assert est.ep0_write_lines == est.ep1_write_lines
    else:
        assert est.ep0_stamps == 1 and est.ep1_stamps == 0
        assert est.ep1_write_lines == 0


def test_dual_pipe_rx_mux_238_cycles_and_zero_bank_collisions() -> None:
    net = PacketizedL7NullNetwork(ranks=8)
    rx = net.simulate_dual_pipe_rx_mux(14, 14, disjoint_peer_banks=True)
    assert rx.elapsed_cycles == 238
    assert rx.placed_payload_beats == 448
    assert rx.bank_write_collisions == 0
    assert rx.effective_payload_gbps_milli == 20078


def test_moe_union_duplication_and_owner_sharded_hc_reduction() -> None:
    cfg = qwen4_35b_a3b_config(routed_weight_format="q4_0", dense_weight_format="q8_0")
    u40 = expected_active_experts(40, 256, 8)
    u80 = expected_active_experts(80, 256, 8)
    assert 2 * u40 > u80 * 1.50

    dup_40_40 = qwen4_moe_split_duplication_bytes_per_rank(
        cfg, ranks=8, subcohort_rows=(40, 40)
    )
    dup_128_128 = qwen4_moe_split_duplication_bytes_per_rank(
        cfg, ranks=8, subcohort_rows=(128, 128)
    )
    # Splitting R=80 -> 40+40 duplicates far more expert weights than R=256 -> 128+128
    # Wait: at R=128, U(128)=251.5, 2*U(128)=503 vs U(256)=255.9 -> both duplicate ~247 experts,
    # whereas intra-layer single-cohort overlap duplicates 0 bytes!
    assert dup_40_40 > 500_000_000
    assert dup_128_128 > dup_40_40
    assert qwen4_moe_split_duplication_bytes_per_rank(cfg, ranks=8, subcohort_rows=(80,)) == 0

    rep = analyze_qwen4_stage_roofline(
        cfg, ranks=8, writer_requests=16, mtp_draft_k=4, reader_rows=0, owner_sharded_hc=False
    )
    own = analyze_qwen4_stage_roofline(
        cfg, ranks=8, writer_requests=16, mtp_draft_k=4, reader_rows=0, owner_sharded_hc=True
    )
    assert own.hc_ple_bytes_per_rank < rep.hc_ple_bytes_per_rank // 6
    assert own.napkin_floor_ms < rep.napkin_floor_ms


def test_stage_resequenced_single_queue_overlap_zero_amplification() -> None:
    stages = tuple(
        StageDescriptor(
            pre_collective_compute_ps=100_000_000,
            overlap_local_compute_ps=0,
            collective_wire_ps=90_000_000,
        )
        for _ in range(4)
    )
    tot, cmp_ps, raw_w, _, exp_w, _ = simulate_stage_resequenced_queue(
        stages, subcohort_count=2, tail_amplification_ppm=1_000_000, sm_contention_ppm=0
    )
    assert cmp_ps == 800_000_000
    assert raw_w == 720_000_000
    assert exp_w == 90_000_000
    assert tot == 890_000_000


@pytest.mark.parametrize("ranks", [8, 16, 32, 64])
def test_decoupled_multi_rank_planner_prefers_zero_dup_over_moe_split_at_w16(
    ranks: int,
) -> None:
    cfg = qwen4_35b_a3b_config()
    net = PacketizedL7NullNetwork(ranks=ranks, wire_flight_cycles=500)
    planner = StageResequencedSingleQueuePlanner(cfg, network=net)
    profile = TailFreeKernelProfile(
        reference_ranks=8,
        gdn_ms=5.332,
        sparse_attn_ms=4.647,
        moe_ms=9.167,
        head_ms=0.578,
        mtp_ms=2.873,
    )
    evals = {
        e.schedule_name: e
        for e in planner.evaluate_all_schedules(
            kernel_profile=profile,
            writer_requests=16,
            mtp_draft_k=4,
            reader_rows=0,
            context_tokens=131072,
        )
    }
    intra = evals["intra_layer_zero_duplication_overlap"]
    non_ov_own = evals["non_overlapped_owner_hc"]
    non_ov_rep = evals["non_overlapped_replicated_hc"]
    conv = evals["conventional_tail_amplified_overlap"]

    assert intra.total_period_ps < non_ov_own.total_period_ps < non_ov_rep.total_period_ps
    assert intra.moe_duplication_penalty_ps == 0
    assert evals["two_subcohort_stage_overlap"].total_period_ps < conv.total_period_ps


def test_duplex_bar_service_curve_and_multi_oscillator_clock_drift() -> None:
    net = PacketizedL7NullNetwork(ranks=8)
    duplex_tuned = DuplexBarClockDriftConfig(flight_ns=1500, guard_ns=1200)
    r0 = net.simulate_duplex_collective_op(ScheduledCollectiveMode.FULL_ALLREDUCE, 256, duplex_tuned)
    r1 = net.simulate_duplex_collective_op(ScheduledCollectiveMode.GROUP_TRANSPOSE, 256, duplex_tuned)
    r2 = net.simulate_duplex_collective_op(ScheduledCollectiveMode.OWNER_MULTICAST, 256, duplex_tuned)
    r3 = net.simulate_duplex_collective_op(ScheduledCollectiveMode.OWNER_REDUCE, 256, duplex_tuned)

    trunk_256_ps = (
        40 * r1.calendar_interval_ps
        + 79 * r2.calendar_interval_ps
        + 1 * r0.calendar_interval_ps
        + 39 * r3.calendar_interval_ps
    )
    assert trunk_256_ps == 34_734_168_000

    # 32-row read ring overflow check on Mode 1 (src_rows = ceil(rows / 4)):
    r1_fit = net.simulate_duplex_collective_op(ScheduledCollectiveMode.GROUP_TRANSPOSE, 80, duplex_tuned)
    assert r1_fit.slot_cycles == 21
    assert r1.slot_cycles > 21

    # Row-scaled session horizon reduces multi-oscillator drift bound vs flat 900 ms horizon:
    r3_flat = net.simulate_duplex_collective_op(ScheduledCollectiveMode.OWNER_REDUCE, 8, duplex_tuned)
    r3_scaled = net.simulate_duplex_collective_op(
        ScheduledCollectiveMode.OWNER_REDUCE,
        8,
        DuplexBarClockDriftConfig(
            flight_ns=1500,
            guard_ns=1200,
            session_horizon_cycles=42_700_000,
        ),
    )
    assert r3_scaled.calendar_interval_ps < r3_flat.calendar_interval_ps


def test_balanced_duplex_and_selective_4stripe_zero_moe_duplication_overlap() -> None:
    net = PacketizedL7NullNetwork(ranks=8)
    bal = balanced_duplex_bar_clock_drift_config()
    r1_bal = net.simulate_duplex_collective_op(
        ScheduledCollectiveMode.GROUP_TRANSPOSE, 256, bal
    )
    assert r1_bal.slot_cycles == 21

    stages: list[SelectiveStageDescriptor] = []
    for layer in range(40):
        stages.append(
            SelectiveStageDescriptor(
                stage_subcohort_count=2,
                collective_ops_per_subcohort=2,
                pre_collective_compute_ps=220_000_000,
                overlap_local_compute_ps=115_000_000,
                collective_wire_ps=110_000_000,
            )
        )
        stages.append(
            SelectiveStageDescriptor(
                stage_subcohort_count=1,
                collective_ops_per_subcohort=1,
                pre_collective_compute_ps=240_000_000,
                overlap_local_compute_ps=95_000_000,
                collective_wire_ps=90_000_000,
            )
        )
        if layer + 1 < 40:
            stages.append(
                SelectiveStageDescriptor(
                    stage_subcohort_count=2,
                    collective_ops_per_subcohort=1,
                    pre_collective_compute_ps=25_000_000,
                    overlap_local_compute_ps=25_000_000,
                    collective_wire_ps=45_000_000,
                )
            )
    res = simulate_selective_stage_resequenced_queue(
        tuple(stages), max_subcohorts=2, reserve_table_capacity=512
    )
    assert res.total_collective_ops == 278
    assert res.fits_reserve_table is True
    assert res.exposed_collective_ps < 1_000_000_000
