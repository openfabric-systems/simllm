"""Request arrival processes.

Arrival times are produced in seconds on the virtual clock. Length
distributions and shared-prefix structure will live in sibling modules; an
arrival process only decides *when* requests enter the system.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from numbers import Integral
from pathlib import Path

import numpy as np

from simllm.core.precision import WorkloadLevel

MMPP_ARRIVALS_AUTHORITY = "simllm-mmpp-arrivals-v1"


class PoissonArrivals:
    """Open-loop Poisson arrivals at ``rate_rps`` requests per second."""

    precision_workload_level = WorkloadLevel.POISSON_ARRIVALS

    def __init__(self, rate_rps: float, seed: int = 0):
        if rate_rps <= 0:
            raise ValueError("rate_rps must be positive")
        self.rate_rps = rate_rps
        self._rng = np.random.default_rng(seed)

    def times(self, n: int) -> np.ndarray:
        """Return ``n`` absolute arrival times in seconds, starting at 0."""
        gaps = self._rng.exponential(1.0 / self.rate_rps, size=n)
        return np.cumsum(gaps)

    def __iter__(self) -> Iterator[float]:
        t = 0.0
        while True:
            t += float(self._rng.exponential(1.0 / self.rate_rps))
            yield t


class MmppArrivals:
    """Two-state continuous-time Markov-modulated Poisson process (WORK-2).

    Models bursty arrivals alternating between ``low_rate_rps`` and
    ``high_rate_rps`` with CTMC transition rates ``low_to_high_rate_hz`` and
    ``high_to_low_rate_hz``, simulated exactly via competing exponential clocks.
    """

    precision_workload_level = WorkloadLevel.POISSON_ARRIVALS

    def __init__(
        self,
        low_rate_rps: float,
        high_rate_rps: float,
        low_to_high_rate_hz: float,
        high_to_low_rate_hz: float,
        *,
        seed: int = 0,
        initial_state: str = "stationary",
    ) -> None:
        for name, val in (
            ("low_rate_rps", low_rate_rps),
            ("high_rate_rps", high_rate_rps),
            ("low_to_high_rate_hz", low_to_high_rate_hz),
            ("high_to_low_rate_hz", high_to_low_rate_hz),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"{name} must be a real number")
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if float(high_rate_rps) < float(low_rate_rps):
            raise ValueError("high_rate_rps must be >= low_rate_rps")
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise TypeError("seed must be an integer")
        if initial_state not in ("stationary", "low", "high"):
            raise ValueError(
                "initial_state must be 'stationary', 'low', or 'high'"
            )

        self.low_rate_rps = float(low_rate_rps)
        self.high_rate_rps = float(high_rate_rps)
        self.low_to_high_rate_hz = float(low_to_high_rate_hz)
        self.high_to_low_rate_hz = float(high_to_low_rate_hz)
        self.seed = int(seed)
        self.initial_state = initial_state
        self._rng = np.random.default_rng(self.seed)

    @property
    def stationary_high_prob(self) -> float:
        denom = self.low_to_high_rate_hz + self.high_to_low_rate_hz
        return self.low_to_high_rate_hz / denom

    @property
    def stationary_low_prob(self) -> float:
        denom = self.low_to_high_rate_hz + self.high_to_low_rate_hz
        return self.high_to_low_rate_hz / denom

    @property
    def stationary_mean_rate_rps(self) -> float:
        return (
            self.stationary_low_prob * self.low_rate_rps
            + self.stationary_high_prob * self.high_rate_rps
        )

    @property
    def asymptotic_idc(self) -> float:
        """Exact asymptotic count index of dispersion I(inf) = lim Var(N(T))/E[N(T)]."""
        q_sum = self.low_to_high_rate_hz + self.high_to_low_rate_hz
        delta = self.high_rate_rps - self.low_rate_rps
        num = (
            2.0
            * (delta * delta)
            * self.low_to_high_rate_hz
            * self.high_to_low_rate_hz
        )
        den = (q_sum * q_sum * q_sum) * self.stationary_mean_rate_rps
        return 1.0 + (num / den)

    def _draw_initial_state(self) -> int:
        if self.initial_state == "low":
            return 0
        if self.initial_state == "high":
            return 1
        return 1 if float(self._rng.random()) < self.stationary_high_prob else 0

    def times(self, n: int) -> np.ndarray:
        """Return ``n`` absolute arrival times in seconds, starting from t = 0."""
        if isinstance(n, bool) or not isinstance(n, Integral):
            raise TypeError("n must be an integer")
        count = int(n)
        if count < 0:
            raise ValueError("n must be nonnegative")
        if count == 0:
            return np.empty(0, dtype=np.float64)

        out = np.empty(count, dtype=np.float64)
        state = self._draw_initial_state()
        t = 0.0
        idx = 0
        while idx < count:
            lam = self.high_rate_rps if state == 1 else self.low_rate_rps
            q_sw = (
                self.high_to_low_rate_hz
                if state == 1
                else self.low_to_high_rate_hz
            )
            total_rate = lam + q_sw
            t += float(self._rng.exponential(1.0 / total_rate))
            if float(self._rng.random()) < (lam / total_rate):
                out[idx] = t
                idx += 1
            else:
                state = 1 - state
        return out

    def __iter__(self) -> Iterator[float]:
        state = self._draw_initial_state()
        t = 0.0
        while True:
            lam = self.high_rate_rps if state == 1 else self.low_rate_rps
            q_sw = (
                self.high_to_low_rate_hz
                if state == 1
                else self.low_to_high_rate_hz
            )
            total_rate = lam + q_sw
            t += float(self._rng.exponential(1.0 / total_rate))
            if float(self._rng.random()) < (lam / total_rate):
                yield t
            else:
                state = 1 - state


class TraceArrivals:
    """Replay absolute arrival times (seconds) from a one-column text file."""

    precision_workload_level = WorkloadLevel.FIXED_TRACE

    def __init__(self, path: str | Path):
        self.times_s = np.loadtxt(Path(path), ndmin=1)
        if np.any(np.diff(self.times_s) < 0):
            raise ValueError("trace arrival times must be non-decreasing")

    def times(self, n: int | None = None) -> np.ndarray:
        return self.times_s if n is None else self.times_s[:n]
