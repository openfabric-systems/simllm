"""The parts of the study that need no engine.

    python runtime_arm.py PACKAGES refusals OUT
    python runtime_arm.py PACKAGES speed OUT REQUESTS REPEATS

``refusals`` gives the lowerer and the step sink what they must not take. ``speed`` lets the
runtime execute one large step and says how long that took.
"""

from __future__ import annotations

import hashlib
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
PACKAGES = Path(sys.argv[1])
sys.path.insert(0, str(PACKAGES))

from study_io import EXPECTED, write_answer

import simllm
from simllm.backends import DeviceRuntimeStepSink, ObservedStepLowerer, SerialStepLowererConfig
from simllm.compute import GPU_ENVELOPES, ModelDims
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    ComputeWork,
    ExecutionGraph,
    ExecutionObservations,
    ExecutionOperation,
    KvCacheAction,
    KvCacheWork,
    KvPoolSpec,
    OperationCorrelation,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
)

if not Path(simllm.__file__).is_relative_to(PACKAGES):
    raise RuntimeError(f"simllm comes from {simllm.__file__}")

#: one block of 16 tokens
BLOCK_TOKENS = 16
QUEUE = "cuda:0:kv"


# What the lowerer and the step sink refuse


def refusals() -> dict[str, Any]:
    """Offer one prefill of ten tokens to settings that do not fit to it."""

    layers, token_bytes = 3, 256
    rate = EXPECTED["cells"]["same-step-prefix"]["rate_bps"]
    record = StepRecord(
        0, 0, [ScheduledRequest("a", RequestPhase.PREFILL, 10, context_length=10)]
    )

    def work(action: KvCacheAction, **rest: Any) -> KvCacheWork:
        return KvCacheWork(action=action, pool_id="pool", request_id="a", block_ids=("1",), **rest)

    span = {"token_start": 0, "token_end": 10}
    moved = {"byte_count": 10 * token_bytes, **span}
    operations = [
        ("pool-0", work(KvCacheAction.ALLOCATE)),
        ("pool-1", work(KvCacheAction.WRITE, **span)),
    ] + [
        (f"layer-{layer}-{action.value}", work(action, layer=layer, **moved))
        for layer in range(layers)
        for action in (KvCacheAction.WRITE, KvCacheAction.READ)
    ]
    observations = ExecutionObservations(
        operations=tuple(ExecutionOperation(name, 0, QUEUE, item) for name, item in operations)
    )

    def config(rate_bps: int | None) -> SerialStepLowererConfig:
        dims = ModelDims(
            num_layers=layers,
            hidden_size=128,
            intermediate_size=512,
            num_heads=4,
            num_kv_heads=2,
            head_size=32,
            vocab_size=8192,
        )
        return SerialStepLowererConfig(
            dims=dims, gpu=GPU_ENVELOPES["h100"], tp_ranks=(0,), kv_service_rate_bps=rate_bps
        )

    def sink(num_layers: int | None = layers, **profile: int) -> DeviceRuntimeStepSink:
        pool = KvPoolSpec(
            pool_id="pool",
            block_bytes=BLOCK_TOKENS * token_bytes * layers,
            block_tokens=BLOCK_TOKENS,
            capacity_blocks=8,
            num_layers=num_layers,
        )
        profile = {"hbm_rate_bps": rate} | profile
        return DeviceRuntimeStepSink(
            config(rate),
            runtime=CoarseDeviceRuntime(CoarseDeviceProfile(**profile), kv_pools=(pool,)),
        )

    # the same settings without the mistake work
    sink()
    ObservedStepLowerer(config(rate)).lower(record, observations)
    ObservedStepLowerer(config(None)).lower(record, None)
    return {
        "a lowerer without a KV rate gets KV observations": message(
            lambda: ObservedStepLowerer(config(None)).lower(record, observations)
        ),
        "a lowerer with a KV rate gets a step without them": message(
            lambda: ObservedStepLowerer(config(rate)).lower(record, None)
        ),
        "a KV rate that is not the memory rate of the runtime": message(
            lambda: sink(hbm_rate_bps=rate + 1)
        ),
        "a runtime whose pool is not declared by layers": message(lambda: sink(num_layers=None)),
        "a runtime that also charges launches": message(lambda: sink(launch_service_ps=1)),
    }


def message(action: Callable[[], Any]) -> dict[str, Any]:
    try:
        action()
    except ValueError as error:
        return {"refused": "ValueError", "message": str(error), "steps_before": 0}
    return {"refused": None, "message": "", "steps_before": 0}


# How long the runtime needs


def large_step(requests: int, layers: int) -> tuple[ExecutionGraph, ExecutionGraph]:
    """Return the blocks of some requests and a step in the shape of the new ones.

    Every layer has two KV operations for each request before its computation. All of them are
    reads, because the old runtime knows no pool that its layers write.
    """

    block_bytes = BLOCK_TOKENS * 2048 * layers
    names = [f"request-{index}" for index in range(requests)]

    def access(name: str, action: KvCacheAction, **rest: Any) -> KvCacheWork:
        return KvCacheWork(
            action=action, pool_id="pool", request_id=name, block_ids=(name,), **rest
        )

    span = {"token_start": 0, "token_end": BLOCK_TOKENS}
    read = {"byte_count": block_bytes, **span}
    blocks = [
        (f"{action.value}-{name}", access(name, action, **rest))
        for name in names
        for action, rest in ((KvCacheAction.ALLOCATE, {}), (KvCacheAction.WRITE, span))
    ]
    step: list[tuple[str, Any]] = []
    for layer in range(layers):
        step += [
            (f"layer-{layer}-{which}-{name}", access(name, KvCacheAction.READ, **read))
            for which in ("first", "second")
            for name in names
        ]
        kernel = ComputeWork("layer", nominal_duration_ps=1_000_000, flops=1, hbm_bytes=1)
        step.append((f"layer-{layer}", kernel))

    def chain(index: int, items: list[tuple[str, Any]]) -> ExecutionGraph:
        operations, before = [], ()
        for name, work in items:
            is_kv = isinstance(work, KvCacheWork)
            requests_of_it = (work.request_id,) if is_kv else tuple(names)
            operations.append(
                ExecutionOperation(
                    name,
                    0,
                    QUEUE if is_kv else "cuda:0:compute",
                    work,
                    participant_local_depends_on=before,
                    correlation=OperationCorrelation(request_ids=requests_of_it),
                )
            )
            before = (name,)
        return ExecutionGraph(
            execution_id=f"step-{index}",
            step_index=index,
            released_at_ps=0,
            operations=tuple(operations),
            completion_operation_ids=before,
        )

    return chain(0, blocks), chain(1, step)


def speed(requests: int, repeats: int) -> dict[str, Any]:
    layers = EXPECTED["speed"]["layers"]
    blocks, step = large_step(requests, layers)
    pool = KvPoolSpec(
        pool_id="pool",
        block_bytes=BLOCK_TOKENS * 2048 * layers,
        block_tokens=BLOCK_TOKENS,
        capacity_blocks=requests,
    )
    seconds, digests = [], set()
    for _ in range(repeats):
        runtime = CoarseDeviceRuntime(
            CoarseDeviceProfile(hbm_rate_bps=18_760_000_000_000), kv_pools=(pool,)
        )
        runtime.execute(blocks)
        began = time.perf_counter()
        result = runtime.execute(step)
        seconds.append(time.perf_counter() - began)
        whole = repr((result, runtime.last_report, runtime.last_kv_report))
        digests.add(hashlib.sha256(whole.encode()).hexdigest())
    (digest,) = digests
    return {
        "operations": len(step.operations),
        "result_sha256": digest,
        "seconds": round(min(seconds), 3),
    }


def main() -> None:
    lane, out, *numbers = sys.argv[2:]
    write_answer(Path(out), {"refusals": refusals, "speed": speed}[lane](*map(int, numbers)))


if __name__ == "__main__":
    main()
