"""Exercise queued V100 timing with synthetic integer picosecond observations."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from simllm.compute import (
    DurationEstimate,
    KernelRequestShape,
    KernelSpec,
    StageDescriptor,
    simulate_stage_resequenced_queue,
)
from simllm.compute.v100_timing import CLOCKS, V100TimingProvider
from simllm.compute.volta import V100_PCIE_FP16, V100_STREAM_HMMA_FP16

GPU = V100_STREAM_HMMA_FP16


@pytest.fixture
def fit() -> dict:
    return {
        "projection_ps": {
            (33, 512): 100,
            (33, 2048): 300,
            (33, 4096): 800,
            (161, 512): 500,
            (161, 2048): 1300,
            (161, 4096): 2000,
            (513, 512): 2200,
            (513, 2048): 3400,
            (513, 4096): 4900,
        },
        "score_ps": {256: 100, 1024: 400, 4096: 700, 8192: 900},
        "transfer_ps": {1: 200, 2: 300, 4: 700, 8: 1500},
        "launch_ps": {"stream": 2000, "graph": 1200, "native_queue": 600, "isolated": 3000},
        "uncertainty": {"project": 0.1, "score": 0.2, "transfer": 0.3, "launch": 0.4},
    }


@pytest.fixture
def provider(fit: dict) -> V100TimingProvider:
    return V100TimingProvider(**fit)


def test_exact_knots_and_independent_launch_intervals(
    provider: V100TimingProvider, fit: dict
) -> None:
    for point, ps in fit["projection_ps"].items():
        assert provider.projection(*point) == DurationEstimate(ps, "measured", 0.1)
    for keys, ps in fit["score_ps"].items():
        assert provider.score(keys) == DurationEstimate(ps, "measured", 0.2)
    for groups, ps in fit["transfer_ps"].items():
        assert provider.transfer(groups) == DurationEstimate(ps, "measured", 0.3)
    for probe, ps in fit["launch_ps"].items():
        assert provider.launch(probe) == DurationEstimate(ps, "measured", 0.4)
    with pytest.raises(KeyError):
        provider.launch("missing")


def test_interpolation_uses_the_local_rectangle(provider: V100TimingProvider) -> None:
    assert provider.projection(97, 512) == DurationEstimate(300, "interpolated", 0.1)
    assert provider.projection(33, 1536) == DurationEstimate(233, "interpolated", 0.1)
    # Halfway across the first row interval and two thirds across the width interval.
    assert provider.projection(97, 1536) == DurationEstimate(633, "interpolated", 0.1)
    assert provider.projection(337, 3072) == DurationEstimate(2900, "interpolated", 0.1)
    for keys, ps in [(768, 300), (2560, 550), (5120, 750)]:
        assert provider.score(keys) == DurationEstimate(ps, "interpolated", 0.2)
    for groups, ps in [(3, 500), (6, 1100)]:
        assert provider.transfer(groups) == DurationEstimate(ps, "interpolated", 0.3)


def test_round_once_after_both_axes(fit: dict) -> None:
    # Corner offsets average to 0.75. Rounding either axis first would lose one ps.
    base = 2**54
    fit["projection_ps"].update(
        {(33, 512): base, (33, 2048): base + 1, (161, 512): base + 1, (161, 2048): base + 1}
    )
    assert V100TimingProvider(**fit).projection(97, 1280).duration_ps == base + 1


def test_compute_provider_dispatch(provider: V100TimingProvider) -> None:
    project = KernelSpec("project", 0, 0, (("width", 1536), ("outputs", 97), *CLOCKS))
    score = KernelSpec("score", 0, 0, (*CLOCKS, ("keys", 2560)))
    assert provider.estimate(project, GPU) == provider.projection(97, 1536)
    assert provider.estimate(score, GPU) == provider.score(2560)
    for gpu in (V100_PCIE_FP16, replace(GPU, peak_flops=1)):
        with pytest.raises(KeyError):
            provider.estimate(score, gpu)
    for invalid in (
        replace(score, name="selector"),
        replace(score, config=(("keys", 2560),)),
        replace(score, config=(("sm_mhz", 1005), ("memory_mhz", 850), ("keys", 2560))),
        replace(score, config=(*score.config, ("heads", 8))),
        replace(score, family_kernels=(project,)),
        replace(score, request_shapes=(KernelRequestShape(2, 10),)),
    ):
        with pytest.raises(KeyError):
            provider.estimate(invalid, GPU)
    with pytest.raises(ValueError, match="duplicate"):
        provider.estimate(replace(score, config=(*score.config, ("keys", 2560))), GPU)


def test_reject_extrapolation_and_noninteger_shapes(provider: V100TimingProvider) -> None:
    for outputs, width in [(32, 512), (514, 512), (33, 511), (33, 4097)]:
        with pytest.raises(KeyError):
            provider.projection(outputs, width)
    for keys in (255, 8193):
        with pytest.raises(KeyError):
            provider.score(keys)
    for groups in (0, 9):
        with pytest.raises(KeyError):
            provider.transfer(groups)
    for groups in (True, 1.0, 1.5):
        with pytest.raises(ValueError):
            provider.transfer(groups)


def test_fit_requires_complete_positive_tables(fit: dict) -> None:
    del fit["projection_ps"][161, 2048]
    with pytest.raises(ValueError, match="rectangular"):
        V100TimingProvider(**fit)
    fit["projection_ps"][161, 2048] = 1300
    for field, invalid in (
        ("score_ps", {256: 100, 4096: 700}),
        ("transfer_ps", {1: 200, 8: 0}),
        ("launch_ps", {"stream": True}),
        ("launch_ps", {"": 300}),
        ("uncertainty", {"project": 0.1}),
        ("uncertainty", {**fit["uncertainty"], "score": float("nan")}),
        ("uncertainty", {**fit["uncertainty"], "transfer": -0.1}),
    ):
        with pytest.raises(ValueError):
            V100TimingProvider(**{**fit, field: invalid})


def test_round_trip_and_corrupt_fit(provider: V100TimingProvider, tmp_path: Path) -> None:
    path = provider.save(tmp_path / "timing.json")
    restored = V100TimingProvider.load(path)
    assert restored.pricing_provenance() == provider.pricing_provenance()
    assert restored.projection(97, 1536) == provider.projection(97, 1536)
    assert restored.save(tmp_path / "copy.json").read_bytes() == path.read_bytes()
    data = provider.pricing_provenance()
    for field, invalid in (
        ("schema", "unknown"),
        ("gpu", V100_PCIE_FP16.name),
        ("sm_mhz", 1200),
        ("memory_mhz", 877.0),
        ("score_ps", data["score_ps"] * 2),
        ("transfer_ps", [[1, 2, 3]]),
        ("extra", True),
    ):
        path.write_text(json.dumps({**data, field: invalid}), encoding="utf-8")
        with pytest.raises(ValueError):
            V100TimingProvider.load(path)
    path.write_text('{"gpu": "a", "gpu": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        V100TimingProvider.load(path)


def test_overlap_counts_each_interval_once(provider: V100TimingProvider) -> None:
    local = provider.projection(97, 1536).duration_ps
    for groups in (3, 6):
        wire = provider.transfer(groups).duration_ps
        for concurrent in (False, True):
            stage = StageDescriptor(
                pre_collective_compute_ps=0 if concurrent else local,
                overlap_local_compute_ps=local if concurrent else 0,
                collective_wire_ps=wire,
            )
            elapsed, compute, raw, *_ = simulate_stage_resequenced_queue((stage,))
            assert (compute, raw) == (local, wire)
            assert elapsed == (max(local, wire) if concurrent else local + wire)


def test_captured_profile_and_device_holdouts(tmp_path: Path) -> None:
    from examples.v100_timing_v1 import run_study as study

    model, report = study.calibrated()
    assert report == json.loads((study.HERE / "holdout.json").read_text())
    assert (
        model.save(tmp_path / "model.json").read_bytes()
        == (study.HERE / "profile.json").read_bytes()
    )
    for family, count in (("project", 208), ("score", 24), ("transfer", 14)):
        result = report[f"{family}.unseen.model"]
        assert result["n"] == count
        assert result["p50"] < min(0.15, report[f"{family}.unseen.nearest"]["p50"])
        if family != "transfer":
            assert result["p50"] < report[f"{family}.unseen.peak"]["p50"]
    for n in (33, 161, 513):
        for k in (512, 1792, 4096):
            for keys in (256, 3584, 8192):
                for groups in range(1, 9):
                    costs = study.explore(model, n, k, keys, groups)
                    assert costs["concurrent_ps"] < costs["serial_ps"]


def test_marker_train_and_clock_limits() -> None:
    from examples.v100_timing_v1 import run_study as study

    model = V100TimingProvider.load(study.HERE / "profile.json")
    clock = model.launch("native_idle_1_sent_entry_est")
    assert clock.bound == "clock-aligned" and 0.5 < clock.uncertainty < 1
    assert model.launch("native_idle_1_sent_tag").duration_ps > clock.duration_ps
    for backend in ("native", "stream", "graph", "graph_wait", "graph_wait_publish"):
        a, b = (model.marker_train(backend, n) for n in (452, 462))
        mid = model.marker_train(backend, 457)
        assert mid.bound == "interpolated" and a.bound == b.bound == "measured"
        assert mid.duration_ps == round((a.duration_ps + b.duration_ps) / 2)
    for args in (
        ("native", 451),
        ("stream", 463),
        ("graph_wait_flush", 452),
        ("native", 452, "host"),
        ("graph", 452, "terminal"),
    ):
        with pytest.raises(KeyError):
            model.marker_train(*args)


def test_ten_launch_sensitivity_uses_paired_deltas() -> None:
    from examples.v100_timing_v1 import run_study as study

    model = V100TimingProvider.load(study.HERE / "profile.json")
    for backend in ("native", "stream", "graph", "graph_wait", "graph_wait_publish"):
        assert study.fusion_sensitivity(model, backend, 0)["choice"] == "separate"
        result = study.fusion_sensitivity(model, backend, 1)
        assert result["choice"] == "fused"
        assert (
            study.fusion_sensitivity(model, backend, result["break_even_fraction"])["choice"]
            == "tie"
        )
    assert study.fusion_sensitivity(model, "native", 1)["fusion_saving_ps"] == 17_088_000
    with pytest.raises(ValueError):
        study.fusion_sensitivity(model, "graph", 1.1)
