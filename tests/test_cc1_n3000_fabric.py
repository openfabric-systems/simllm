"""Independent resource and service checks for the CC1 N3000 example."""

import pytest

from examples.v100_cc1_n3000_v1.fabric import (
    DDR_AB_ESTIMATE,
    DEVICE,
    LIMIT75,
    REFERENCE_SHELL,
    Resources,
    capacity,
    cells,
    refill_gbps,
    wire_ticks,
)


@pytest.mark.parametrize(
    "width,ticks",
    [(64, 82), (66, 82), (128, 83), (256, 86), (512, 102), (1024, 126), (2560, 214)],
)
def test_permutation_calendar(width, ticks):
    assert wire_ticks(width) == ticks
    rows = cells(width)
    assert len(rows) == 7 * ((width + 255) // 256)
    assert sum(c.payload for c in rows) == 7 * width
    for index, cell in enumerate(rows):
        assert cell.shift == 1 + index % 7
        assert cell.plane == index % 4
        assert cell.start_ns == index // 4 * 128
        assert sorted((src + cell.shift) % 8 for src in range(8)) == list(range(8))


def test_shared_issue_counts_header_and_rounds_to_core_clock():
    row = cells(256, serialized=True)
    assert [c.start_ns for c in row] == [0, 30, 60, 90, 132, 162, 192]
    assert wire_ticks(256, serialized=True) == 90
    assert wire_ticks(66, padding=True) == 83
    assert wire_ticks(66, padding=True) == wire_ticks(128)
    # Link serialization still matters with an unrealistically small slot.
    constrained = cells(256, plane_slot_ns=1, planes=1, ranks=3)
    assert constrained[-1].start_ns == 103


def test_tail_and_propagation_round_only_at_completion():
    # For one shift and four planes, a short tail can finish first.
    row = cells(257, ranks=2, padding=True)
    assert [(c.offset, c.payload, c.padded) for c in row] == [(0, 256, 256), (256, 1, 64)]
    assert row[-1].finish_ps < row[0].finish_ps
    assert wire_ticks(257, ranks=2, padding=True) == 78
    assert wire_ticks(257, ranks=2, padding=True, propagation_ns=1046) == 79


def test_shell_capacity_uses_actual_network_once():
    small = capacity()
    assert small.increment == Resources(0, 768, 640)
    assert small.total == Resources(270_371, 2321, 788)
    assert small.headroom == Resources(156_829, 392, 730)
    assert small.margin75 == Resources(50_028, -287, 350)
    assert small.codec_lut6 == 32_384
    assert small.raw_gbps == 34.048
    assert capacity(emif=DDR_AB_ESTIMATE).total == Resources(273_771, 2401, 788)
    assert small.delivered_gbps == 24.0
    assert small.converter_gbps == small.effective_gbps == 14.4
    large = capacity(1024, freq_mhz=250)
    assert large.total == Resources(270_371, 2321, 1300)
    assert large.margin75.dsp == -162
    assert large.codec_lut6 == 45_696
    assert large.effective_gbps == 18.0


def test_memory_ports_are_independent_of_local_copies():
    extra = Resources(5100, 50, 1)
    copy = capacity(banks=2, emif=extra, other=Resources(2200, 12, 0))
    assert copy.matrix_m20k == 1024 and copy.side_m20k == 256 and copy.operand_m20k == 128
    assert copy.total == REFERENCE_SHELL + Resources(7300, 1470, 641)
    assert copy.headroom.m20k < 0
    assert copy.raw_gbps == capacity().raw_gbps
    assert capacity(ddr_ports=1).effective_gbps == 8.512
    assert capacity(delivered_gbps=12).effective_gbps == 12
    assert capacity(fmt="fp32", banks=2).matrix_m20k == 2048


def test_router_and_gpu_controls_and_strict_headroom():
    route = capacity(256, mixer=False, decoders=0)
    assert route.increment == Resources(0, 256, 256)
    assert route.codec_lut6 == 0 and route.converter_gbps is None
    assert route.effective_gbps == 24.0
    assert capacity(0, mixer=False, router=False).total == REFERENCE_SHELL
    for field in ("alm", "m20k", "dsp"):
        limit = getattr(LIMIT75, field)
        assert limit < 0.75 * getattr(DEVICE, field) <= limit + 1


def test_refill_window_bound():
    assert refill_gbps(462_848, 2276) == pytest.approx(12.738, abs=0.001)
    assert refill_gbps(462_848, 2276, setup_ticks=4) == pytest.approx(12.7324, abs=0.001)
    assert refill_gbps(135_168, 3604) == pytest.approx(2.3473, abs=0.001)
    with pytest.raises(ValueError):
        refill_gbps(128, 5)


@pytest.mark.parametrize(
    "options",
    [{"ranks": 1}, {"plane_gbps": 0}, {"propagation_ns": -1}, {"padding": True, "cell_bytes": 61}],
)
def test_infeasible_transport(options):
    with pytest.raises(ValueError):
        wire_ticks(256, **options)


@pytest.mark.parametrize(
    "options",
    [{"lanes": 0}, {"decoders": 0}, {"emif": Resources(-1)}, {"delivered_gbps": float("nan")}],
)
def test_infeasible_capacity(options):
    with pytest.raises(ValueError):
        capacity(**options)


def test_fitted_costs_do_not_duplicate_ports_or_endpoint_shell():
    from examples.v100_cc1_n3000_v1.fabric import (
        FITTED_AB,
        FITTED_ROUTER,
        FITTED_STAGING,
        LIMIT75,
        REFERENCE_SHELL,
        subsystem_resources,
    )

    assert subsystem_resources(staging=False, router=False) == REFERENCE_SHELL
    both = subsystem_resources()
    assert both == REFERENCE_SHELL + FITTED_AB + FITTED_ROUTER + FITTED_STAGING
    assert both - subsystem_resources(staging=False) == FITTED_STAGING
    assert both - subsystem_resources(router=False) == FITTED_ROUTER
    assert (LIMIT75 - both).m20k == -335
