"""Run into one refusal of the KV service for SGLang, in every way that leads to it.

    python refusals.py JOB.json

A refusal has a process of its own, as every live engine has. The job names it and brings a
small cell, in which an engine would run. Options of the server are SGLang's own
``ServerArgs``, and the simulated worker gets them as a scheduler gives them to it.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import engine_arm
import predict

Attempt = Callable[[dict[str, Any], dict[str, Any]], None]


def a_server_with(**options: Any) -> Attempt:
    """Let the simulated worker start for a server with these options."""

    def attempt(job: dict[str, Any], notes: dict[str, Any]) -> None:
        from sglang.srt.server_args import ServerArgs

        from simllm.adapters.sglang.worker import SimTpModelWorker, SimWorkerConfig, configure

        settings = job["cell"]["engine"]
        configure(
            step_sink=engine_arm.step_sink(job), config=SimWorkerConfig(kv_service="per-layer")
        )
        common = {
            "model_path": job["model"],
            "device": "cpu",
            "dtype": engine_arm.DTYPE,
            "page_size": settings["page_tokens"],
            "context_length": settings["context_length"],
            "max_total_tokens": settings["pool_tokens"],
            "disable_overlap_schedule": True,
            "disable_cuda_graph": True,
            "skip_tokenizer_init": True,
        }
        notes["options"] = options
        args = ServerArgs(**common | options)
        SimTpModelWorker(server_args=args, gpu_id=0, ps=None, nccl_port=0)

    return attempt


def a_sink_of(**settings: Any) -> Attempt:
    """Let an engine make its first pass with a sink whose pool fits other settings."""

    def attempt(job: dict[str, Any], notes: dict[str, Any]) -> None:
        other = deepcopy(job)
        for name, value in settings.items():
            place = other["cell"]["engine"] if name in other["cell"]["engine"] else None
            place = other["model_config"] if place is None else place
            place[name] = value(place[name])
            notes["sink_with"] = {name: place[name]}
        start(job, engine_arm.step_sink(other), notes, kv_service="per-layer")[1].step()

    return attempt


def start(job: dict[str, Any], sink: Any, notes: dict[str, Any], **config: Any) -> tuple:
    """Return an engine that has the first request of the cell and has made no pass yet."""

    from simllm.adapters.sglang.pump import tokenized_generate_request

    scheduler, pump, worker = engine_arm.build_engine(job, sink, **config)
    first = predict.expand(job["cell"]["workload"], job["gaps"])[0]
    pump.submit(
        [
            tokenized_generate_request(
                request_id=first["name"],
                input_token_ids=predict.vllm.prompt_tokens(first["prompt"]),
                max_new_tokens=max(first["outputs"], 4),
            )
        ]
    )
    notes["engine"] = "live"
    return scheduler, pump, worker


def a_sink_without_a_pool(job: dict[str, Any], notes: dict[str, Any]) -> None:
    start(job, engine_arm.sink_without_a_pool(job), notes, kv_service="per-layer")


def a_projected_communicator(job: dict[str, Any], notes: dict[str, Any]) -> None:
    from simllm.adapters.sglang.worker import SimWorkerConfig

    SimWorkerConfig(kv_service="per-layer", project_communicator=True, communicator_tp_size=1)


def a_used_pool(job: dict[str, Any], notes: dict[str, Any]) -> None:
    """Begin to follow a scheduler after its first step."""

    from simllm.adapters.sglang import LayerKvObserver

    scheduler, pump, worker = start(job, engine_arm.sink_without_a_pool(job), notes)
    pump.step()
    sink = engine_arm.step_sink(job)
    LayerKvObserver(sink.kv_pool.num_layers, sink, worker.clock).follow(scheduler)
    pump.step()


def a_changed_pool(job: dict[str, Any], notes: dict[str, Any]) -> None:
    """Take a page from the free list of the allocator, which the scheduler knows nothing of."""

    sink = engine_arm.step_sink(job)
    execute, notes["steps"] = sink.runtime.execute, []

    def seen(graph: Any) -> Any:
        result = execute(graph)
        notes["steps"].append("before the change" if allocator is None else "after it")
        return result

    allocator = None
    sink.runtime.execute = seen
    scheduler, pump, _ = start(job, sink, notes, kv_service="per-layer")
    pump.step()
    allocator = scheduler.token_to_kv_pool_allocator
    allocator.free_pages = allocator.free_pages[1:]
    pump.step()
    pump.step()


#: for every refusal the ways to run into it
WRONG: dict[str, tuple[Attempt, ...]] = {
    "a step sink without a KV pool": (a_sink_without_a_pool,),
    "a projected communicator beside the KV service": (a_projected_communicator,),
    "a pool whose pages have another size": (a_sink_of(page_tokens=lambda size: size * 2),),
    "a pool with another number of pages": (a_sink_of(pool_tokens=lambda count: count * 2),),
    "a pool with other bytes for a token": (
        a_sink_of(num_key_value_heads=lambda heads: heads // 2),
    ),
    "steps that overlap": (a_server_with(disable_overlap_schedule=False),),
    "more than one rank": (
        a_server_with(tp_size=2), a_server_with(pp_size=2), a_server_with(dp_size=2)
    ),
    "an engine that only computes prompts or only decodes": (
        a_server_with(
            disaggregation_mode="prefill", disaggregation_transfer_backend="mooncake"
        ),
        a_server_with(disaggregation_mode="decode", disaggregation_transfer_backend="fake"),
    ),
    "a cache behind the GPU": (
        a_server_with(enable_hierarchical_cache=True),
        a_server_with(enable_lmcache=True),
        a_server_with(enable_flexkv=True),
        a_server_with(enable_hisparse=True),
    ),
    "speculative decoding": (a_server_with(speculative_algorithm="NGRAM"),),
    "priorities that preempt": (a_server_with(enable_priority_scheduling=True),),
    "sessions that stay open": (
        a_server_with(enable_streaming_session=True),
        a_server_with(enable_session_radix_cache=True),
    ),
    "a scheduler that has used its pool already": (a_used_pool,),
    "a change of the pool behind the observer": (a_changed_pool,),
}


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    os.environ.update(engine_arm.SETTINGS)
    engine_arm.load_packages(job)
    found = []
    for attempt in WRONG[job["refusal"]]:
        notes: dict[str, Any] = {"error": None, "message": None}
        try:
            attempt(job, notes)
        except (RuntimeError, TypeError, ValueError) as error:
            notes |= {"error": type(error).__name__, "message": str(error)}
        found.append(notes)
    Path(job["out"]).joinpath("answer.json").write_text(
        json.dumps({"attempts": found}, indent=1, sort_keys=True), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
