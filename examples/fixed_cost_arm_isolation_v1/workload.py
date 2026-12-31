"""The steps of this study, in names that the code of the freeze commit has too."""

from __future__ import annotations

import hashlib
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from study_io import EXPECTED

from simllm.backends import HtsimStepSink, HtsimStepSinkConfig
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.core import RequestPhase, ScheduledRequest, StepRecord
from simllm.placement import declared_manifest

WORKLOAD = EXPECTED["workload"]
LAYERS = WORKLOAD["num_layers"]
FLUID, PACKETS = WORKLOAD["profiles"]
RATES = WORKLOAD["link_rates_gbps"]
PLACEMENTS = EXPECTED["placements"]
#: seven programs of this study run side by side
WORKERS = max(2, (os.cpu_count() or 2) // 6)

DENSE = ModelDims(
    num_layers=LAYERS,
    hidden_size=WORKLOAD["hidden_size"],
    intermediate_size=16384,
    num_heads=32,
    num_kv_heads=8,
    head_size=128,
    vocab_size=32000,
    dtype_bytes=WORKLOAD["dtype_bytes"],
)
EXPERTS = replace(
    DENSE,
    num_experts=WORKLOAD["num_experts"],
    top_k=WORKLOAD["top_k"],
    moe_intermediate_size=2048,
    local_num_experts=2,
)


class FixedProvider(ComputeProvider):
    """The frozen computation of a step, whatever the kernel."""

    def estimate(self, kernel: Any, gpu: Any) -> DurationEstimate:
        return DurationEstimate(1000 * LAYERS * WORKLOAD["layer_calc_ns"], bound="measured")


def narrowed(profile: Any, widths: tuple[int, ...], *, cheaper_ps: int = 0) -> Any:
    """The profile with some of its widths, and with less to pay for them."""

    intercepts = tuple(
        (width, intercept_ps - cheaper_ps)
        for width, intercept_ps in profile.participant_latency_ps
        if width in widths
    )
    return replace(
        profile,
        profile_id=f"narrowed-{'-'.join(map(str, widths))}",
        participant_latency_ps=intercepts,
        source_transport_ps=tuple(e for e in profile.source_transport_ps if e[0] in widths),
        provenance=replace(
            profile.provenance,
            participant_latency_band_ps=tuple((width, ps, ps) for width, ps in intercepts),
        ),
    )


def step(tokens: int) -> StepRecord:
    """A prompt, or one token of a request whose prompt has been read."""

    phase, length = RequestPhase.PREFILL, tokens
    if tokens == WORKLOAD["tokens"]["decode"]:
        phase, length = RequestPhase.DECODE, tokens + WORKLOAD["tokens"]["prefill"]
    request = ScheduledRequest("r", phase, tokens, context_length=length)
    return StepRecord(0, 0, [request], num_sampled=1, sampled_request_ids=["r"])


def config(
    workdir: Path, placement: str, *, network: str = FLUID, gbps: int = 400, **options: Any
) -> HtsimStepSinkConfig:
    place = PLACEMENTS[placement]
    several = place["dp"] > 1
    return HtsimStepSinkConfig(
        **{
            "dims": EXPERTS if several else DENSE,
            "tp_ranks": range(place["tp"]),
            "ep_ranks": range(place["tp"] * place["dp"]) if several else None,
            "placement_manifest": declared_manifest(**place),
            "provider": FixedProvider(),
            "profile": network,
            "linkspeed_bps": gbps * 10**9,
            "workdir": workdir,
            **options,
        }
    )


@dataclass(frozen=True)
class Ran:
    """What one step reported, and the digests of its GOAL and completion files."""

    result: Any
    outcome: Any
    locality: Any
    timing: Any
    files: dict[str, str]

    @property
    def step_ps(self) -> int:
        return self.result.step_latency_ps


def run(placement: str, *, tokens: int = WORKLOAD["tokens"]["prefill"], **options: Any) -> Ran:
    with tempfile.TemporaryDirectory() as folder:
        sink = HtsimStepSink(config(Path(folder), placement, **options))
        result = sink(step(tokens))
        files = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(folder).iterdir())
            if path.suffix in (".goal", ".csv")
        }
    [outcome], [locality] = sink.outcomes, sink.locality_outcomes
    [timing] = sink.collective_timing_outcomes or [None]
    return Ran(result, outcome, locality, timing, files)


def run_all(jobs: dict[Any, dict[str, Any]]) -> dict[Any, Ran]:
    with ProcessPoolExecutor(WORKERS) as pool:
        running = {name: pool.submit(run, **job) for name, job in jobs.items()}
        return {name: one.result() for name, one in running.items()}
