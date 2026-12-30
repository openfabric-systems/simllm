"""Unit tests for BACK-45 mixed-media crossing inspection and ownership flips."""

from __future__ import annotations

from fractions import Fraction

import pytest

from simllm.backends import (
    CO_CRITICAL_OWNER,
    DEFAULT_NEAR_CROSSING_FACTOR,
    FABRIC_OWNER,
    GPU_COMPUTE_MEDIUM,
    KERNEL_OWNER,
    NVLINK_MEDIUM,
    NVLINK_OWNER,
    StepLocalityOutcome,
    compare_step_ownership_flip,
    inspect_step_crossing,
)
from simllm.core import StepResult


def _make_locality(
    step_index: int,
    *,
    local: tuple[int, ...],
    fabric: tuple[int, ...],
    medium: tuple[str, ...],
    base: tuple[int, ...] | None = None,
    operation_ids: tuple[tuple[str, ...], ...] = (),
) -> tuple[StepResult, StepLocalityOutcome]:
    base_tuple = (0,) * len(local) if base is None else base
    composed = tuple(
        b + max(loc, fab)
        for loc, fab, b in zip(local, fabric, base_tuple, strict=True)
    )
    nvlink_service = sum(
        loc for loc, med in zip(local, medium, strict=True) if med == NVLINK_MEDIUM
    )
    outcome = StepLocalityOutcome(
        step_index=step_index,
        authority="placement-manifest",
        compatibility_fast_path=False,
        total_directed_bytes=900_000,
        fabric_directed_bytes=600_000,
        nvlink_directed_bytes=300_000 if nvlink_service > 0 else 0,
        fabric_segments=4,
        nvlink_segments=2 if nvlink_service > 0 else 0,
        phase_count=sum(1 for med in medium if med == NVLINK_MEDIUM),
        backend_runs=sum(1 for fab in fabric if fab > 0),
        compute_service_ps=sum(
            loc
            for loc, med in zip(local, medium, strict=True)
            if med == GPU_COMPUTE_MEDIUM
        ),
        nvlink_service_ps=nvlink_service,
        nvlink_bandwidth_bytes_per_second=25_000_000_000,
        fabric_phase_service_ps=fabric,
        composed_phase_service_ps=composed,
        local_phase_service_ps=local,
        base_phase_latency_ps=base_tuple,
        local_phase_medium=medium,
        artifact_count=len(composed),
        artifact_operation_ids=operation_ids,
    )
    result = StepResult(
        step_index=step_index,
        step_latency_ps=sum(composed),
        completed_at_ps=sum(composed),
    )
    return result, outcome


def test_inspect_step_crossing_exact_ratios_and_three_regime_ladder() -> None:
    assert DEFAULT_NEAR_CROSSING_FACTOR == Fraction(2, 1)
    media = (GPU_COMPUTE_MEDIUM, NVLINK_MEDIUM, NVLINK_MEDIUM)
    ops = (("compute-0",), ("dispatch-0",), ("combine-0",))

    res_fab, loc_fab = _make_locality(
        0,
        local=(1_000, 6_000_000, 6_000_000),
        fabric=(0, 8_000_000, 8_000_000),
        medium=media,
        operation_ids=ops,
    )
    rep_fab = inspect_step_crossing(res_fab, loc_fab)
    assert rep_fab.mixed_media_count == 2
    assert rep_fab.near_crossing_count == 2
    assert rep_fab.fabric_owned_mixed_count == 2
    assert rep_fab.co_critical_count == 0
    assert rep_fab.nvlink_owned_mixed_count == 0
    assert rep_fab.min_mixed_dominance_ratio == Fraction(4, 3)
    assert rep_fab.max_mixed_dominance_ratio == Fraction(4, 3)
    assert rep_fab.artifacts[0].owner == KERNEL_OWNER
    assert not rep_fab.artifacts[0].is_mixed_media
    assert rep_fab.artifacts[1].local_over_fabric_ratio == Fraction(3, 4)

    res_tie, loc_tie = _make_locality(
        0,
        local=(1_000, 8_000_000, 8_000_000),
        fabric=(0, 8_000_000, 8_000_000),
        medium=media,
        operation_ids=ops,
    )
    rep_tie = inspect_step_crossing(res_tie, loc_tie)
    assert rep_tie.co_critical_count == 2
    assert rep_tie.min_mixed_dominance_ratio == Fraction(1, 1)
    assert rep_tie.step_attribution.media.co_critical_ps == 16_000_000
    assert rep_tie.step_attribution.masked.nvlink_ps == 0
    assert rep_tie.step_attribution.masked.fabric_ps == 0

    res_nv, loc_nv = _make_locality(
        0,
        local=(1_000, 10_000_000, 10_000_000),
        fabric=(0, 8_000_000, 8_000_000),
        medium=media,
        operation_ids=ops,
    )
    rep_nv = inspect_step_crossing(res_nv, loc_nv)
    assert rep_nv.nvlink_owned_mixed_count == 2
    assert rep_nv.min_mixed_dominance_ratio == Fraction(5, 4)
    assert rep_nv.step_attribution.media.nvlink_ps == 20_000_000
    assert rep_nv.step_attribution.masked.fabric_ps == 16_000_000

    flip_to_tie = compare_step_ownership_flip(res_fab, loc_fab, res_tie, loc_tie)
    assert flip_to_tie.flipped_indices == (1, 2)
    assert flip_to_tie.flip_counts_by_pair == ((FABRIC_OWNER, CO_CRITICAL_OWNER, 2),)
    assert flip_to_tie.step_latency_delta_ps == 0
    assert flip_to_tie.fabric_ps_delta == -16_000_000
    assert flip_to_tie.co_critical_ps_delta == 16_000_000
    assert flip_to_tie.masked_nvlink_ps_delta == -12_000_000

    flip_to_nv = compare_step_ownership_flip(res_tie, loc_tie, res_nv, loc_nv)
    assert flip_to_nv.flipped_indices == (1, 2)
    assert flip_to_nv.flip_counts_by_pair == ((CO_CRITICAL_OWNER, NVLINK_OWNER, 2),)
    assert flip_to_nv.step_latency_delta_ps == 4_000_000
    assert flip_to_nv.nvlink_ps_delta == 20_000_000
    assert flip_to_nv.co_critical_ps_delta == -16_000_000
    assert flip_to_nv.masked_fabric_ps_delta == 16_000_000


def test_single_medium_and_far_from_crossing_classification() -> None:
    res, loc = _make_locality(
        0,
        local=(1_000, 5_000, 5_000),
        fabric=(0, 0, 2_081_920),
        medium=(GPU_COMPUTE_MEDIUM, NVLINK_MEDIUM, NVLINK_MEDIUM),
    )
    report = inspect_step_crossing(res, loc, near_factor=2)
    assert report.mixed_media_count == 1
    assert report.near_crossing_count == 0
    assert not report.artifacts[1].is_mixed_media
    assert report.artifacts[1].dominance_ratio is None
    assert report.artifacts[2].is_mixed_media
    assert not report.artifacts[2].is_near_crossing
    assert report.min_mixed_dominance_ratio == Fraction(2_081_920, 5_000)


def test_crossing_inspector_and_comparison_refusals() -> None:
    res, loc = _make_locality(
        0,
        local=(1_000, 6_000_000),
        fabric=(0, 8_000_000),
        medium=(GPU_COMPUTE_MEDIUM, NVLINK_MEDIUM),
        operation_ids=(("c0",), ("d0",)),
    )

    with pytest.raises(ValueError, match="requires a simulated StepLocalityOutcome"):
        inspect_step_crossing(res, None)

    with pytest.raises(ValueError, match="near_factor must be at least 1"):
        inspect_step_crossing(res, loc, near_factor=Fraction(9, 10))

    with pytest.raises(TypeError, match="near_factor must be an integer or Fraction"):
        inspect_step_crossing(res, loc, near_factor=True)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="near_factor must be an integer or Fraction"):
        inspect_step_crossing(res, loc, near_factor=1.5)  # type: ignore[arg-type]

    bad_res = StepResult(
        step_index=0,
        step_latency_ps=res.step_latency_ps + 1,
        completed_at_ps=res.completed_at_ps + 1,
    )
    with pytest.raises(ValueError, match="conserve the step makespan"):
        inspect_step_crossing(bad_res, loc)

    stripped_nvlink = StepLocalityOutcome(
        step_index=0,
        authority="placement-manifest",
        compatibility_fast_path=False,
        total_directed_bytes=1024,
        fabric_directed_bytes=512,
        nvlink_directed_bytes=512,
        fabric_segments=1,
        nvlink_segments=1,
        phase_count=1,
        backend_runs=1,
        compute_service_ps=0,
        nvlink_service_ps=500,
        nvlink_bandwidth_bytes_per_second=1,
        fabric_phase_service_ps=(800,),
        composed_phase_service_ps=(800,),
    )
    with pytest.raises(ValueError, match="requires the per-artifact medium projection"):
        inspect_step_crossing(StepResult(0, 800, 800), stripped_nvlink)

    res_other_len, loc_other_len = _make_locality(
        0,
        local=(1_000,),
        fabric=(0,),
        medium=(GPU_COMPUTE_MEDIUM,),
    )
    with pytest.raises(ValueError, match="artifact count"):
        compare_step_ownership_flip(res, loc, res_other_len, loc_other_len)

    res_other_ops, loc_other_ops = _make_locality(
        0,
        local=(1_000, 8_000_000),
        fabric=(0, 8_000_000),
        medium=(GPU_COMPUTE_MEDIUM, NVLINK_MEDIUM),
        operation_ids=(("c0",), ("combine-different",)),
    )
    with pytest.raises(ValueError, match="operation_ids changed"):
        compare_step_ownership_flip(res, loc, res_other_ops, loc_other_ops)
