"""First-principles mechanism predictor for the SGL-36 load-delay surface study.

This module imports neither SGLang nor any live serving session. It derives
pre-run throughput, per-token request delay, and median/p95 TTFT and TPOT bands
solely from:
1. the field-addressed two-point measured Granite decode batch-service surface
   (`examples/pd_session_load_delay_v1/surface.json`, SHA-256 `26fc547d...`),
2. the static Granite per-rank roofline prefill byte count and NVLink /
   `rnic-nn-fluid` 48-phase MoE all-to-all closed forms, and
3. the static parent round-robin clock loop and stock SGLang `get_next_batch_to_run`
   queue-transition rules audited at pinned commit `bfeae4e79`.

Zero observed SGLang curve values and zero fitted parameters enter this model.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from simllm.calibration.batch_service_surface import (
    BatchServicePoint,
    interpolate_batch_service_ps,
)

PS_PER_SECOND = 1_000_000_000_000
OUTPUT_TOKENS = 4
REQUESTS_PER_CELL = 32
MAX_BATCH_SIZE = 8
HANDOFF_PS = 100_000_000

POOL_RATIOS: tuple[tuple[int, int], ...] = ((1, 1), (1, 2), (2, 1))
PROMPT_LENGTHS: tuple[int, ...] = (8, 16)
OFFERED_LOADS: tuple[int, ...] = (50, 150, 250, 500, 1_000, 2_000, 4_000)
HELD_OUT_LOADS: tuple[int, ...] = (250, 2_000)

# Static Granite 8-way per-rank geometry constants used by sglang_pd_session_v1:
# attention_bytes (18,874,368) + resident_moe_bytes (301,989,888) + lm_head_bytes (100,669,440)
PREFILL_STATIC_WEIGHT_AND_HEAD_BYTES = 421_533_696
KV_BYTES_PER_CONTEXT_TOKEN = 6_144
B100_EFFECTIVE_BW_BYTES_PER_SECOND = 5_600_000_000_000  # 8.0 TB/s * 0.7
NUM_LAYERS = 24
PHASES_PER_STEP = 2 * NUM_LAYERS
LAYER_CALC_QUANTUM_PS = NUM_LAYERS * 1_000
NVLINK_BYTES_PER_SECOND = 450_000_000_000
FLUID_PROPAGATION_PS = 2_000_000
FLUID_PS_PER_BYTE_400G = 20

THREE_SIGMA_MULTIPLIER = 3
INTERPOLATED_SURFACE_UNCERTAINTY = Fraction(15, 100)
TIMING_SCENARIOS: tuple[str, ...] = ("lower", "central", "upper")


def fraction_json(value: Fraction | int) -> dict[str, int]:
    """Serialize one exact rational without float rounding."""

    rational = Fraction(value)
    return {"numerator": rational.numerator, "denominator": rational.denominator}


def fraction_from_json(payload: dict[str, int]) -> Fraction:
    """Deserialize one exact rational emitted by :func:`fraction_json`."""

    return Fraction(payload["numerator"], payload["denominator"])


def direction(left: Fraction, right: Fraction) -> str:
    """Return an exact signed movement label across adjacent offered loads."""

    if right > left:
        return "increase"
    if right < left:
        return "decrease"
    return "flat"


def quantile_median_ps(values: list[int] | tuple[int, ...]) -> Fraction:
    """Exact midpoint median over N sorted integer observations."""

    if not values:
        raise ValueError("quantile values must not be empty")
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return Fraction(ordered[mid])
    return Fraction(ordered[mid - 1] + ordered[mid], 2)


def quantile_p95_ps(values: list[int] | tuple[int, ...]) -> Fraction:
    """Exact nearest-rank 95th percentile (`ceil(0.95 * N) - 1`)."""

    if not values:
        raise ValueError("quantile values must not be empty")
    ordered = sorted(values)
    index = max(0, -(-(95 * len(ordered)) // 100) - 1)
    return Fraction(ordered[index])


def quantile_median_fraction(values: list[Fraction] | tuple[Fraction, ...]) -> Fraction:
    """Exact midpoint median over N sorted rational observations."""

    if not values:
        raise ValueError("quantile values must not be empty")
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def quantile_p95_fraction(values: list[Fraction] | tuple[Fraction, ...]) -> Fraction:
    """Exact nearest-rank 95th percentile over N sorted rational observations."""

    if not values:
        raise ValueError("quantile values must not be empty")
    ordered = sorted(values)
    index = max(0, -(-(95 * len(ordered)) // 100) - 1)
    return ordered[index]


def moe_collective_service_ps(role_engines: int, total_new_tokens: int) -> int:
    """Exact 48-phase MoE all-to-allv service under NVLink + rnic-nn-fluid."""

    ep_width = 8 * role_engines
    per_pair_bytes = (total_new_tokens * 8 * 1024 * 2) // ep_width
    if per_pair_bytes == 0:
        return 0
    local_peak_bytes = 7 * per_pair_bytes
    local_ns = -(-(local_peak_bytes * 1_000_000_000) // NVLINK_BYTES_PER_SECOND)
    local_phase_ps = local_ns * 1_000
    if role_engines == 1:
        fabric_phase_ps = 0
    else:
        remote_peak_bytes = 8 * per_pair_bytes
        fabric_phase_ps = (
            FLUID_PROPAGATION_PS + FLUID_PS_PER_BYTE_400G * remote_peak_bytes
        )
    return PHASES_PER_STEP * max(local_phase_ps, fabric_phase_ps)


def prefill_step_service_ps(
    prefill_engines: int,
    batch_size: int,
    prompt_tokens: int,
) -> int:
    """Exact prefill step duration from RooflineProvider(0.7) + 48 MoE phases."""

    total_tokens = batch_size * prompt_tokens
    bytes_moved = (
        PREFILL_STATIC_WEIGHT_AND_HEAD_BYTES
        + KV_BYTES_PER_CONTEXT_TOKEN * total_tokens
    )
    est_ps = int((bytes_moved / B100_EFFECTIVE_BW_BYTES_PER_SECOND) * PS_PER_SECOND)
    comp_ps = (est_ps // LAYER_CALC_QUANTUM_PS) * LAYER_CALC_QUANTUM_PS
    return comp_ps + moe_collective_service_ps(prefill_engines, total_tokens)


def surface_cv_envelope_ppm(points: tuple[BatchServicePoint, ...]) -> int:
    """Three-CV clock-perturbation envelope from the measured decode surface."""

    max_cv_ppm = max(round(point.uncertainty_fraction * 1_000_000) for point in points)
    return THREE_SIGMA_MULTIPLIER * max_cv_ppm


def decode_step_service_ps(
    points: tuple[BatchServicePoint, ...],
    decode_engines: int,
    batch_size: int,
    scenario: str = "central",
) -> int:
    """Decode step duration from imported batch surface + 48 MoE phases."""

    if scenario not in TIMING_SCENARIOS:
        raise ValueError(f"unknown timing scenario {scenario!r}")
    base_est = interpolate_batch_service_ps(points, batch_size)
    if scenario != "central":
        env_ppm = surface_cv_envelope_ppm(points)
        exact_sizes = {point.batch_size for point in points}
        if batch_size not in exact_sizes:
            interp_ppm = int(INTERPOLATED_SURFACE_UNCERTAINTY * 1_000_000)
            env_ppm = max(env_ppm, interp_ppm)
        factor = 1_000_000 + (env_ppm if scenario == "upper" else -env_ppm)
        scaled = Fraction(base_est * factor, 1_000_000)
        base_est = (
            scaled.numerator // scaled.denominator
            if scenario == "lower"
            else -(-scaled.numerator // scaled.denominator)
        )
    comp_ps = (base_est // LAYER_CALC_QUANTUM_PS) * LAYER_CALC_QUANTUM_PS
    return comp_ps + moe_collective_service_ps(decode_engines, batch_size)


class _EngineModel:
    """Pinned SGLang `get_next_batch_to_run` state machine (`chunked_prefill_size=-1`)."""

    def __init__(self, role: str, role_engines: int) -> None:
        self.role = role
        self.role_engines = role_engines
        self.waiting: list[int] = []
        self.running: list[int] = []
        self.batch_is_full = False
        self.last_was_extend = False
        self.last_extend: list[int] = []
        self.unfinished = 0

    @property
    def has_unfinished(self) -> bool:
        return self.unfinished > 0

    def submit(self, request_index: int) -> None:
        self.waiting.append(request_index)
        self.unfinished += 1

    def step(
        self,
        *,
        remaining_visits: list[int],
        prompt_tokens: int,
        points: tuple[BatchServicePoint, ...],
        scenario: str,
    ) -> tuple[tuple[int, ...] | None, int]:
        if self.last_was_extend:
            survivors = [r for r in self.last_extend if remaining_visits[r] > 0]
            if len(survivors) < len(self.last_extend):
                self.batch_is_full = False
            if self.role == "prefill":
                # Prefill requests have max_new_tokens=1, so all finish in EXTEND.
                self.running.clear()
                self.batch_is_full = False
            elif survivors:
                if not self.running:
                    # scheduler.py:3158-3159 replaces empty running_batch with
                    # last_batch, whose batch_is_full starts False.
                    self.running = list(survivors)
                    self.batch_is_full = False
                else:
                    self.running.extend(survivors)
            self.last_was_extend = False
            self.last_extend = []

        new_batch: list[int] | None = None
        if not self.batch_is_full and self.waiting:
            free_slots = MAX_BATCH_SIZE - len(self.running)
            if free_slots <= 0:
                self.batch_is_full = True
            else:
                had_overflow = len(self.waiting) > free_slots
                take = min(len(self.waiting), free_slots)
                new_batch = self.waiting[:take]
                del self.waiting[:take]
                if had_overflow:
                    self.batch_is_full = True

        if new_batch is not None:
            if self.role == "prefill":
                duration_ps = prefill_step_service_ps(
                    self.role_engines,
                    len(new_batch),
                    prompt_tokens,
                )
            else:
                duration_ps = decode_step_service_ps(
                    points,
                    self.role_engines,
                    len(new_batch),
                    scenario,
                )
            self.last_was_extend = True
            self.last_extend = list(new_batch)
            return tuple(new_batch), duration_ps

        if self.running:
            initial_bs = len(self.running)
            self.running = [r for r in self.running if remaining_visits[r] > 0]
            if not self.running:
                self.batch_is_full = False
                return None, 0
            if len(self.running) < initial_bs:
                self.batch_is_full = False
            duration_ps = decode_step_service_ps(
                points,
                self.role_engines,
                len(self.running),
                scenario,
            )
            return tuple(self.running), duration_ps

        return None, 0


def simulate_cell(
    points: tuple[BatchServicePoint, ...],
    *,
    prefill_engines: int,
    decode_engines: int,
    prompt_tokens: int,
    offered_load: int,
    scenario: str = "central",
) -> dict[str, Any]:
    """Run the pure first-principles SGLang PD state machine for one cell."""

    interarrival_ps = PS_PER_SECOND // offered_load
    arrivals = [index * interarrival_ps for index in range(REQUESTS_PER_CELL)]
    prefills = [_EngineModel("prefill", prefill_engines) for _ in range(prefill_engines)]
    decodes = [_EngineModel("decode", decode_engines) for _ in range(decode_engines)]
    drivers = (*prefills, *decodes)

    prefill_admitted = [False] * REQUESTS_PER_CELL
    decode_admitted = [False] * REQUESTS_PER_CELL
    handoff_ready_ps: list[int | None] = [None] * REQUESTS_PER_CELL
    prefill_rem = [1] * REQUESTS_PER_CELL
    decode_rem = [OUTPUT_TOKENS] * REQUESTS_PER_CELL
    decode_stamps: list[list[int]] = [[] for _ in range(REQUESTS_PER_CELL)]
    prefill_batches: list[tuple[int, ...]] = []
    decode_batches: list[tuple[int, ...]] = []

    now_ps = 0
    cursor = 0
    while any(len(stamps) < OUTPUT_TOKENS for stamps in decode_stamps):
        for idx in range(REQUESTS_PER_CELL):
            if not prefill_admitted[idx] and arrivals[idx] <= now_ps:
                prefills[idx % prefill_engines].submit(idx)
                prefill_admitted[idx] = True
        for idx in range(REQUESTS_PER_CELL):
            ready = handoff_ready_ps[idx]
            if (
                ready is not None
                and not decode_admitted[idx]
                and ready <= now_ps
            ):
                decodes[idx % decode_engines].submit(idx)
                decode_admitted[idx] = True

        active: _EngineModel | None = None
        for offset in range(len(drivers)):
            d_idx = (cursor + offset) % len(drivers)
            if drivers[d_idx].has_unfinished:
                active = drivers[d_idx]
                cursor = (d_idx + 1) % len(drivers)
                break

        if active is not None:
            rem_list = prefill_rem if active.role == "prefill" else decode_rem
            batch, duration_ps = active.step(
                remaining_visits=rem_list,
                prompt_tokens=prompt_tokens,
                points=points,
                scenario=scenario,
            )
            if batch is None:
                continue
            now_ps += duration_ps
            if active.role == "prefill":
                prefill_batches.append(batch)
                for idx in batch:
                    prefill_rem[idx] -= 1
                    active.unfinished -= 1
                    handoff_ready_ps[idx] = now_ps + HANDOFF_PS
            else:
                decode_batches.append(batch)
                for idx in batch:
                    decode_rem[idx] -= 1
                    decode_stamps[idx].append(now_ps)
                    if decode_rem[idx] == 0:
                        active.unfinished -= 1
            continue

        future = [
            arrivals[idx]
            for idx in range(REQUESTS_PER_CELL)
            if not prefill_admitted[idx] and arrivals[idx] > now_ps
        ]
        future.extend(
            ready
            for idx, ready in enumerate(handoff_ready_ps)
            if ready is not None and not decode_admitted[idx] and ready > now_ps
        )
        if not future:
            raise RuntimeError("SGL-36 mechanism predictor made no progress")
        now_ps = min(future)

    first_admitted = min(arrivals)
    last_completed = max(stamps[-1] for stamps in decode_stamps)
    total_tokens = REQUESTS_PER_CELL * OUTPUT_TOKENS
    throughput = Fraction(total_tokens * PS_PER_SECOND, last_completed - first_admitted)
    per_token_delay = (
        sum(
            (
                Fraction(decode_stamps[idx][-1] - arrivals[idx], OUTPUT_TOKENS)
                for idx in range(REQUESTS_PER_CELL)
            ),
            start=Fraction(),
        )
        / REQUESTS_PER_CELL
    )
    ttfts = [decode_stamps[idx][0] - arrivals[idx] for idx in range(REQUESTS_PER_CELL)]
    tpots = [
        Fraction(decode_stamps[idx][-1] - decode_stamps[idx][0], OUTPUT_TOKENS - 1)
        for idx in range(REQUESTS_PER_CELL)
    ]
    return {
        "throughput_tps": throughput,
        "per_token_delay_ps": per_token_delay,
        "ttft_p50_ps": quantile_median_ps(ttfts),
        "ttft_p95_ps": quantile_p95_ps(ttfts),
        "tpot_p50_ps": quantile_median_fraction(tpots),
        "tpot_p95_ps": quantile_p95_fraction(tpots),
        "max_prefill_batch_size": max(map(len, prefill_batches)),
        "max_decode_batch_size": max(map(len, decode_batches)),
    }


def predict_point_with_bands(
    points: tuple[BatchServicePoint, ...],
    *,
    prefill_engines: int,
    decode_engines: int,
    prompt_tokens: int,
    offered_load: int,
) -> dict[str, Any]:
    """Derive central predictions and physical uncertainty bands for one cell."""

    runs = {
        scenario: simulate_cell(
            points,
            prefill_engines=prefill_engines,
            decode_engines=decode_engines,
            prompt_tokens=prompt_tokens,
            offered_load=offered_load,
            scenario=scenario,
        )
        for scenario in TIMING_SCENARIOS
    }
    central = runs["central"]
    single_decode_step = Fraction(
        decode_step_service_ps(points, decode_engines, 1, "central")
    )
    phase_margin_ps = Fraction(single_decode_step, MAX_BATCH_SIZE)

    def _band(key: str, *, is_rate: bool = False) -> dict[str, dict[str, int]]:
        vals = [runs[s][key] for s in TIMING_SCENARIOS]
        lo = min(vals)
        hi = max(vals)
        if is_rate:
            # Propagate +/-2.5% clock/quantization margin around the scenario hull.
            lo = lo * Fraction(975, 1000)
            hi = hi * Fraction(1025, 1000)
        else:
            lo = max(Fraction(1), lo * Fraction(975, 1000) - phase_margin_ps)
            hi = hi * Fraction(1025, 1000) + phase_margin_ps
        return {"lower": fraction_json(lo), "upper": fraction_json(hi)}

    return {
        "configuration": [prefill_engines, decode_engines, prompt_tokens],
        "held_out": offered_load in HELD_OUT_LOADS,
        "offered_load_requests_per_second": offered_load,
        "predicted": {
            "aggregated_output_throughput_tokens_per_second": fraction_json(
                central["throughput_tps"]
            ),
            "per_token_request_delay_ps": fraction_json(central["per_token_delay_ps"]),
            "ttft_p50_ps": fraction_json(central["ttft_p50_ps"]),
            "ttft_p95_ps": fraction_json(central["ttft_p95_ps"]),
            "tpot_p50_ps": fraction_json(central["tpot_p50_ps"]),
            "tpot_p95_ps": fraction_json(central["tpot_p95_ps"]),
            "max_prefill_batch_size": central["max_prefill_batch_size"],
            "max_decode_batch_size": central["max_decode_batch_size"],
        },
        "bands": {
            "aggregated_output_throughput_tokens_per_second": _band(
                "throughput_tps", is_rate=True
            ),
            "ttft_p50_ps": _band("ttft_p50_ps"),
            "ttft_p95_ps": _band("ttft_p95_ps"),
            "tpot_p50_ps": _band("tpot_p50_ps"),
            "tpot_p95_ps": _band("tpot_p95_ps"),
        },
    }


def load_surface_points(surface_payload: dict[str, Any]) -> tuple[BatchServicePoint, ...]:
    """Validate and extract the two-point Granite decode surface from surface.json."""

    if surface_payload.get("schema") != "simllm-pd-session-load-delay-surface-v1":
        raise ValueError("unexpected decode batch-service surface schema")
    if surface_payload.get("calibration_claim") is not False:
        raise ValueError("candidate surface cannot carry a calibration claim")
    if surface_payload.get("whole_record_loaded") is not False:
        raise ValueError("surface projection must not load the whole candidate record")
    if surface_payload.get("held_out_batch_32_decoded_or_captured") is not False:
        raise ValueError("surface projection must exclude held-out batch-32 row")
    if (
        surface_payload.get("deepseek_row_decoded_or_captured_by_successful_reader")
        is not False
    ):
        raise ValueError("surface projection must exclude DeepSeek rows")
    points = tuple(
        BatchServicePoint(
            batch_size=int(row["batch_size"]),
            duration_ps=int(row["measured_service_ps"]),
            uncertainty_fraction=int(row["trimmed_coefficient_of_variation_ppm"])
            / 1_000_000,
            entry_key_sha256=str(row["entry_key_sha256"]),
            evidence_class=str(row["evidence_class"]),
            split=str(row["split"]),
        )
        for row in surface_payload["points"]
    )
    if tuple(point.batch_size for point in points) != (1, 8):
        raise ValueError("expected exact batch-1 and batch-8 Granite decode points")
    return points


def explain_throughput_segment(
    *,
    decode_engines: int,
    left_load: int,
    right_load: int,
    left_max_decode_batch: int,
    right_max_decode_batch: int,
) -> str:
    """Return a physical queueing explanation for one throughput segment."""

    knee_rps = 840 * decode_engines
    if right_load <= 150:
        return (
            f"Sub-overlap isolated arrivals ({left_load}->{right_load} RPS): "
            "every request completes at batch 1 before the next arrives, so "
            "aggregate completion rate scales almost linearly with arrival rate."
        )
    if left_load < knee_rps:
        return (
            f"Decode batch-amortization regime ({left_load}->{right_load} RPS, "
            f"max decode batch {left_max_decode_batch}->{right_max_decode_batch}): "
            "measured Hopper CUDA-graph decode service scales sublinearly "
            "(1.111 ms at b=1 to 1.893 ms at b=8, 4.69x per-request gain), "
            "so higher decode occupancy raises aggregate output token rate."
        )
    return (
        f"Saturated decode drain compression ({left_load}->{right_load} RPS, "
        f"max decode batch {right_max_decode_batch}): decode engines saturate at "
        "max_running_requests=8 while tighter interarrival spacing shrinks the "
        "32-request admission window relative to the fixed drain tail."
    )


def explain_delay_segment(
    *,
    decode_engines: int,
    left_load: int,
    right_load: int,
) -> str:
    """Return a physical queueing explanation for one per-token delay segment."""

    knee_rps = 840 * decode_engines
    if right_load <= 150:
        return (
            f"Zero-contention isolated regime ({left_load}->{right_load} RPS): "
            "single-request total residency (4.64-5.06 ms) is strictly below the "
            "6.67 ms interarrival spacing at 150 RPS, yielding 0 ps prefill/decode "
            "queue wait and identical batch-1 service on every request."
        )
    if left_load < knee_rps:
        return (
            f"Overlap and non-mixed EXTEND preemption onset ({left_load}->{right_load} RPS): "
            "arrivals overlap active decodes; stock SGLang (chunked_prefill_size=-1) "
            "pauses running_batch to admit newly handed-off decode requests in a "
            "separate EXTEND step while total step duration S(b) rises with batch size."
        )
    return (
        f"Post-knee D/D/c backlog growth ({left_load}->{right_load} RPS): "
        "offered load exceeds the max-batch decode service knee, accumulating "
        "waiting_queue delay behind max_running_requests=8."
    )


def build_surface_predictions(
    points: tuple[BatchServicePoint, ...],
) -> list[dict[str, Any]]:
    """Build all 6 curves, 42 point predictions, 60 held-out bands, and 72 segments."""

    curves: list[dict[str, Any]] = []
    for prefill_engines, decode_engines in POOL_RATIOS:
        for prompt_tokens in PROMPT_LENGTHS:
            configuration_id = (
                f"sglang-p{prefill_engines}-d{decode_engines}-prompt{prompt_tokens}"
            )
            point_rows = [
                predict_point_with_bands(
                    points,
                    prefill_engines=prefill_engines,
                    decode_engines=decode_engines,
                    prompt_tokens=prompt_tokens,
                    offered_load=load,
                )
                for load in OFFERED_LOADS
            ]
            segments: list[dict[str, Any]] = []
            for idx in range(len(point_rows) - 1):
                left = point_rows[idx]
                right = point_rows[idx + 1]
                left_load = left["offered_load_requests_per_second"]
                right_load = right["offered_load_requests_per_second"]
                left_tput = fraction_from_json(
                    left["predicted"]["aggregated_output_throughput_tokens_per_second"]
                )
                right_tput = fraction_from_json(
                    right["predicted"]["aggregated_output_throughput_tokens_per_second"]
                )
                left_delay = fraction_from_json(
                    left["predicted"]["per_token_request_delay_ps"]
                )
                right_delay = fraction_from_json(
                    right["predicted"]["per_token_request_delay_ps"]
                )
                segments.append(
                    {
                        "from_offered_load_rps": left_load,
                        "to_offered_load_rps": right_load,
                        "throughput_direction": direction(left_tput, right_tput),
                        "throughput_explanation": explain_throughput_segment(
                            decode_engines=decode_engines,
                            left_load=left_load,
                            right_load=right_load,
                            left_max_decode_batch=left["predicted"][
                                "max_decode_batch_size"
                            ],
                            right_max_decode_batch=right["predicted"][
                                "max_decode_batch_size"
                            ],
                        ),
                        "per_token_delay_direction": direction(left_delay, right_delay),
                        "per_token_delay_explanation": explain_delay_segment(
                            decode_engines=decode_engines,
                            left_load=left_load,
                            right_load=right_load,
                        ),
                    }
                )
            curves.append(
                {
                    "configuration_id": configuration_id,
                    "prefill_engines": prefill_engines,
                    "decode_engines": decode_engines,
                    "prompt_tokens": prompt_tokens,
                    "points": point_rows,
                    "segments": segments,
                }
            )
    return curves
