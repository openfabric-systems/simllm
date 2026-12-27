"""Opt-in timing for queued one-token V100 kernels and scheduled FPGA transfers.

Kernel observations include dependent dispatch and completion. Launch probes
are separate timing boundaries and are never added to a kernel automatically.
Only the captured FP16 projection and four-head score implementations are
represented. Scoring excludes selection.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections.abc import Mapping
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any

from .provider import ComputeProvider, DurationEstimate, GpuSpec, KernelSpec
from .volta import V100_STREAM_HMMA_FP16

SCHEMA = "simllm-v100-timing-v1"
CLOCKS = (("sm_mhz", 1005), ("memory_mhz", 877))
_FAMILIES = ("project", "score", "transfer", "launch")


def _duration(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("timings must be positive integer picoseconds")
    return value


def _weights(axis: tuple[int, ...], coordinate: int) -> tuple[tuple[int, int], ...]:
    """Return the bracketing coordinates and their unnormalized integer weights."""
    if type(coordinate) is not int:
        raise ValueError("shape coordinates must be integers")
    if not axis[0] <= coordinate <= axis[-1]:
        raise KeyError(f"{coordinate} outside calibrated range {axis[0]}..{axis[-1]}")
    i = bisect_left(axis, coordinate)
    if axis[i] == coordinate:
        return ((coordinate, 1),)
    lower, upper = axis[i - 1], axis[i]
    return ((lower, upper - coordinate), (upper, coordinate - lower))


class _Surface:
    """A complete rectangular calibration grid over one or two integer axes."""

    def __init__(
        self,
        values: Mapping[tuple[int, ...], int],
        limits: tuple[tuple[int, int], ...],
    ) -> None:
        self.values: dict[tuple[int, ...], int] = {}
        for point, ps in values.items():
            if not isinstance(point, tuple) or len(point) != len(limits):
                raise ValueError("incorrect number of shape coordinates")
            if any(type(n) is not int or not lo <= n <= hi for n, (lo, hi) in zip(point, limits)):
                raise ValueError(f"invalid calibration point {point}")
            self.values[point] = _duration(ps)
        self.axes = tuple(tuple(sorted({p[i] for p in self.values})) for i in range(len(limits)))
        for axis, bounds in zip(self.axes, limits):
            if not axis or (axis[0], axis[-1]) != bounds:
                raise ValueError(f"calibration must cover both endpoints of {bounds}")
        if math.prod(map(len, self.axes)) != len(self.values):
            raise ValueError("incomplete rectangular calibration grid")

    def estimate(self, point: tuple[int, ...], uncertainty: float) -> DurationEstimate:
        weights = [_weights(axis, x) for axis, x in zip(self.axes, point, strict=True)]
        if point in self.values:
            return DurationEstimate(self.values[point], "measured", uncertainty)
        numerator = denominator = 0
        for corner in product(*weights):
            coordinates, factors = zip(*corner)
            weight = math.prod(factors)
            numerator += weight * self.values[coordinates]
            denominator += weight
        # Round once after both axes, including at half-picosecond ties.
        return DurationEstimate(
            round(Fraction(numerator, denominator)), "interpolated", uncertainty
        )

    def rows(self) -> list[list[int]]:
        return [[*point, ps] for point, ps in sorted(self.values.items())]


def _read_rows(rows: list[list[int]], dimensions: int) -> dict[Any, int]:
    if not isinstance(rows, list):
        raise TypeError("expected a list of calibration rows")
    values = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != dimensions + 1:
            raise ValueError("incorrect calibration row length")
        if any(type(n) is not int for n in row):
            raise ValueError("calibration rows must contain integers")
        key = row[0] if dimensions == 1 else tuple(row[:-1])
        if key in values:
            raise ValueError(f"duplicate calibration point {key}")
        values[key] = row[-1]
    return values


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


class V100TimingProvider(ComputeProvider):
    """Interpolate measured windows within a fixed implementation and clock domain.

    Supply integer picoseconds and a fitted relative uncertainty for each of
    project, score, transfer and launch. The direct methods use the calibrated
    clocks. KernelSpec queries must declare both clocks explicitly.
    """

    precision_compute_level = "profile-table"

    def __init__(
        self,
        *,
        projection_ps: Mapping[tuple[int, int], int],
        score_ps: Mapping[int, int],
        transfer_ps: Mapping[int, int],
        launch_ps: Mapping[str, int],
        uncertainty: Mapping[str, float],
    ) -> None:
        self._projection = _Surface(projection_ps, ((33, 513), (512, 4096)))
        self._score = _Surface({(k,): v for k, v in score_ps.items()}, ((256, 8192),))
        self._transfer = _Surface({(k,): v for k, v in transfer_ps.items()}, ((1, 8),))
        if not isinstance(launch_ps, Mapping) or any(
            not isinstance(k, str) or not k.strip() for k in launch_ps
        ):
            raise ValueError("launch probes require nonempty names")
        self._launch = {k: _duration(v) for k, v in sorted(launch_ps.items())}
        if (
            "native_idle_1_sent_entry_est" in self._launch
            and "native_idle_1_bracket" not in self._launch
        ):
            raise ValueError("native entry estimate needs a clock bracket")
        if not isinstance(uncertainty, Mapping) or set(uncertainty) != set(_FAMILIES):
            raise ValueError(f"expected relative uncertainties for {_FAMILIES}")
        self._uncertainty: dict[str, float] = {}
        for family in _FAMILIES:
            value = uncertainty[family]
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid relative uncertainty for {family}")
            self._uncertainty[family] = float(value)

    def projection(self, outputs: int, width: int) -> DurationEstimate:
        """Price one FP16 projection with the requested output rows and input width."""
        return self._projection.estimate((outputs, width), self._uncertainty["project"])

    def score(self, keys: int) -> DurationEstimate:
        """Price four-head scoring over the given number of pooled keys."""
        return self._score.estimate((keys,), self._uncertainty["score"])

    def transfer(self, groups: int) -> DurationEstimate:
        """Price scheduled service in 1 KiB groups through receiver DMA."""
        return self._transfer.estimate((groups,), self._uncertainty["transfer"])

    def launch(self, name: str) -> DurationEstimate:
        """Return the complete measured interval for the named launch probe."""
        value = self._launch[name]
        if name == "native_idle_1_sent_entry_est":
            # The midpoint and clock uncertainty must travel together.
            half = self._launch["native_idle_1_bracket"] / 2
            return DurationEstimate(value, "clock-aligned", (half + 1_024_000) / value)
        return DurationEstimate(value, "measured", self._uncertainty["launch"])

    def marker_train(self, backend: str, entries: int, metric: str = "gpu") -> DurationEstimate:
        """Interpolate a whole dependent marker train on one execution backend.

        Driver host, GPU span and synchronized wall intervals overlap. Native
        terminal ends at the last completion receipt. Native and wait cases
        keep 100 windows, varying only the number of marker entries.
        """
        if type(entries) is not int:
            raise ValueError("expected an integer marker count")
        if backend == "native":
            if metric not in ("terminal", "gpu"):
                raise KeyError(metric)
            names = {452: f"native_short_452_{metric}", 462: f"native_long_462_{metric}"}
        elif backend in ("graph", "stream", "graph_wait", "graph_wait_publish"):
            if metric not in ("host", "wall", "gpu"):
                raise KeyError(metric)
            names = {n: f"driver_{backend}_{n}_{metric}" for n in (1, 4, 32, 128, 256, 452, 462)}
        else:
            raise KeyError(backend)
        knots = {n: self._launch[k] for n, k in names.items() if k in self._launch}
        if not knots:
            raise KeyError((backend, metric))
        weights = _weights(tuple(sorted(knots)), entries)
        ps = round(Fraction(sum(knots[k] * w for k, w in weights), sum(w for _, w in weights)))
        bound = "measured" if entries in knots else "interpolated"
        return DurationEstimate(ps, bound, self._uncertainty["launch"])

    def estimate(self, kernel: KernelSpec, gpu: GpuSpec) -> DurationEstimate:
        """Accept project(outputs, width) or score(keys) plus sm_mhz and memory_mhz."""
        if gpu != V100_STREAM_HMMA_FP16:
            raise KeyError("unsupported GPU envelope")
        if kernel.family_kernels or (
            kernel.request_shapes and sum(s.num_new_tokens for s in kernel.request_shapes) != 1
        ):
            raise KeyError("expected a single one-token kernel")
        config = dict(kernel.config)
        if len(config) != len(kernel.config):
            raise ValueError("duplicate kernel configuration axis")
        for axis, expected in CLOCKS:
            value = config.pop(axis, None)
            if type(value) is not int or value != expected:
                raise KeyError(f"expected {axis}={expected}")
        if kernel.name == "project" and config.keys() == {"outputs", "width"}:
            return self.projection(config["outputs"], config["width"])
        if kernel.name == "score" and config.keys() == {"keys"}:
            return self.score(config["keys"])
        raise KeyError(f"unsupported kernel or shape axes for {kernel.name!r}")

    def pricing_provenance(self) -> dict[str, Any]:
        """Return the complete reproducible fit, with duration last in each row."""
        return {
            "schema": SCHEMA,
            "gpu": V100_STREAM_HMMA_FP16.name,
            **dict(CLOCKS),
            "projection_ps": self._projection.rows(),
            "score_ps": self._score.rows(),
            "transfer_ps": self._transfer.rows(),
            "launch_ps": dict(self._launch),
            "uncertainty": dict(self._uncertainty),
        }

    def save(self, path: str | Path) -> Path:
        """Write the calibrated knots and launch intervals as versioned JSON."""
        destination = Path(path)
        payload = json.dumps(self.pricing_provenance(), indent=2, allow_nan=False)
        destination.write_text(payload + "\n", encoding="utf-8", newline="\n")
        return destination

    @classmethod
    def load(cls, path: str | Path) -> V100TimingProvider:
        """Reject incompatible clocks, missing knots and duplicate points."""
        data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
        fields = {
            "schema",
            "gpu",
            "sm_mhz",
            "memory_mhz",
            "projection_ps",
            "score_ps",
            "transfer_ps",
            "launch_ps",
            "uncertainty",
        }
        if not isinstance(data, dict) or set(data) != fields or data["schema"] != SCHEMA:
            raise ValueError("invalid V100 timing schema or fields")
        if data["gpu"] != V100_STREAM_HMMA_FP16.name or any(
            type(data[k]) is not int or data[k] != value for k, value in CLOCKS
        ):
            raise ValueError("unsupported GPU or clock configuration")
        return cls(
            projection_ps=_read_rows(data["projection_ps"], 2),
            score_ps=_read_rows(data["score_ps"], 1),
            transfer_ps=_read_rows(data["transfer_ps"], 1),
            launch_ps=data["launch_ps"],
            uncertainty=data["uncertainty"],
        )
