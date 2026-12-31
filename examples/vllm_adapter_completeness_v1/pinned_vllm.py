"""The lanes of the study that run the pinned vLLM beside the stand-ins.

    python pinned_vllm.py in-process|asynchronous|types|schedules FOLDER

``in-process`` and ``asynchronous`` are family S7, ``types`` is family H5.
``schedules`` was not registered before the first run; it is an observation and
does not count.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import random
import re
from collections import defaultdict
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any

from lanes import (
    BUDGETS,
    GENERATED_TOKENS,
    PROMPT_TOKENS,
    STATISTICS,
    WORKLOAD,
    client_name,
    expert_flags,
    finished_in,
    main,
    observe,
    pipeline_sink,
    rows_of,
    serve,
    totals_of,
    verdict,
)
from vllm import EngineArgs, LLMEngine, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

from simllm.adapters import vllm as adapter
from simllm.adapters.vllm import virtual_stats
from simllm.adapters.vllm_standin import (
    StandinEngine,
    parity,
    small_llama,
    standin_config,
    standin_vllm,
)

TOTALS = [PROMPT_TOKENS, GENERATED_TOKENS] * 2


def engine_flags(folder: Path, **flags: Any) -> dict[str, Any]:
    """The arguments of the workload, with a model folder that has no weights."""

    model = folder / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text(
        json.dumps(
            {
                **vars(small_llama()),
                "model_type": "llama",
                "max_position_embeddings": WORKLOAD["max_model_len"],
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "bos_token_id": 1,
                "eos_token_id": 2,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    return {
        "model": str(model),
        "skip_tokenizer_init": True,
        "enforce_eager": True,
        "dtype": "bfloat16",
        "max_model_len": WORKLOAD["max_model_len"],
        "num_gpu_blocks_override": WORKLOAD["num_gpu_blocks"],
        "max_num_seqs": WORKLOAD["max_num_seqs"],
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "async_scheduling": False,
        **flags,
    }


def prompt(tokens: int) -> dict[str, list[int]]:
    return {"prompt_token_ids": list(range(3, 3 + tokens))}


def sampling(max_tokens: int, **options: Any) -> SamplingParams:
    return SamplingParams(
        max_tokens=max_tokens, temperature=0, ignore_eos=True, detokenize=False, **options
    )


# Family S7


def in_process(folder: Path) -> dict[str, Any]:
    """The engine in one process gives the values of S1."""

    checks, requests = {}, {}
    for budget in BUDGETS:
        name = f"budget{budget}"
        path = folder / f"{name}.jsonl"
        adapter.reset_configuration()
        adapter.configure(config=adapter.SimExecutorConfig(emit_sampled_request_ids=True))
        engine = LLMEngine.from_engine_args(
            EngineArgs(
                **engine_flags(
                    folder / name,
                    distributed_executor_backend=adapter.SimExecutor,
                    tensor_parallel_size=4,
                    max_num_batched_tokens=budget,
                )
            ),
            stat_loggers=[partial(adapter.SimStatLogger, path=path)],
        )
        for request in WORKLOAD["requests"]:
            engine.add_request(
                request["request_id"],
                prompt(request["prompt_tokens"]),
                sampling(request["output_tokens"]),
            )
        while engine.has_unfinished_requests():
            engine.step()
        engine.engine_core.shutdown()
        rows = rows_of(path)
        requests[name] = finished_in(rows)
        checks[f"{name}-values"] = (
            requests[name] == STATISTICS["cells"][f"tp4-{name}"]["requests"]
        )
        checks[f"{name}-totals"] = list(totals_of(rows).values()) == TOTALS
    return verdict(checks, requests=requests)


def recomputed(records: Path, results: Path) -> dict[str, dict[str, Any]]:
    """The latencies once more, straight from the lines of the two streams."""

    first_schedule: dict[str, int] = {}
    tokens: dict[str, list[int]] = defaultdict(list)
    for record, result in zip(rows_of(records), rows_of(results), strict=True):
        for entry in record["scheduled"]:
            first_schedule.setdefault(entry["request_id"], record["virtual_time_ps"])
        for name in record["sampled_request_ids"]:
            tokens[name].append(result["completed_at_ps"])
    return {
        client_name(name): {
            "ttft_ps": times[0] - first_schedule[name],
            "tpot_ps": str(Fraction(times[-1] - times[0], len(times) - 1)),
            "end_to_end_ps": times[-1] - first_schedule[name],
            "generation_tokens": len(times),
        }
        for name, times in tokens.items()
    }


def asynchronous(folder: Path) -> dict[str, Any]:
    """The engine core in another process, and the logger as a plugin.

    Which requests the first step finds depends on their arrival, so relations
    are kept and no values. The user disables the statistics here; the plugin
    alone turns them on.
    """

    statistics, records, results = (
        Path(os.environ[name])
        for name in (
            virtual_stats.VIRTUAL_STATS_ENV,
            virtual_stats.STEP_RECORDS_ENV,
            virtual_stats.STEP_RESULTS_ENV,
        )
    )

    async def client(engine, request):
        count = 0
        async for output in engine.generate(
            prompt(request["prompt_tokens"]),
            sampling(request["output_tokens"], output_kind=RequestOutputKind.DELTA),
            request["request_id"],
        ):
            count += len(output.outputs[0].token_ids)
        return count

    async def serve_all():
        engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                **engine_flags(
                    folder,
                    distributed_executor_backend="simllm.adapters.vllm.SimExecutor",
                    tensor_parallel_size=4,
                    max_num_batched_tokens=32,
                    disable_log_stats=True,
                )
            )
        )
        try:
            counts = await asyncio.gather(
                *(client(engine, request) for request in WORKLOAD["requests"])
            )
            for _ in range(200):  # the final empty step is reported after the last token
                if sum(row["steps"] for row in rows_of(statistics)) == len(rows_of(results)):
                    break
                await asyncio.sleep(0.05)
        finally:
            engine.shutdown()
        return counts

    counts = asyncio.run(serve_all())
    rows = rows_of(statistics)
    finished = finished_in(rows)
    sampled = sum(len(record["sampled_request_ids"]) for record in rows_of(records))
    return verdict(
        {
            "the_core_is_another_process": adapter.latest_executor() is None,
            "every_client_got_three_tokens": counts == [3, 3, 3, 3],
            "totals": list(totals_of(rows).values()) == TOTALS and sampled == GENERATED_TOKENS,
            "four_requests_of_three_tokens": len(finished) == 4
            and {request["generation_tokens"] for request in finished.values()} == {3},
            "equal_to_the_recomputation": finished == recomputed(records, results),
            "every_step_was_seen": sum(row["steps"] for row in rows) == len(rows_of(records)),
        }
    )


# Family H5


def types(folder: Path) -> dict[str, Any]:
    """The transcribed types against the pinned ones."""

    differences, unread = parity.differences_from_vllm(), unread_configuration(folder)
    return verdict(
        {"no_difference": not differences, "nothing_unread": not unread},
        differences=differences,
        unread=unread,
        compared=sorted(name for names in parity._CONTENTS.values() for name in names),
        configuration=[cls.__name__ for cls in parity._CONFIG_CLASSES],
    )


def unread_configuration(folder: Path) -> list[str]:
    """What the stand-in configuration has and nobody reads."""

    read = set()

    def noting(cls):
        def get(self, name):
            read.add((cls, name))
            return object.__getattribute__(self, name)

        return get

    for cls in parity._CONFIG_CLASSES:
        cls.__getattribute__ = noting(cls)
    streams = (virtual_stats.STEP_RECORDS_ENV, virtual_stats.STEP_RESULTS_ENV)
    os.environ.update({name: str(folder / name) for name in streams})
    try:
        with standin_vllm() as standin:
            serve(standin, num_gpu_blocks=None, tensor_parallel_size=2)
            serve(standin, sink=pipeline_sink(), pipeline_parallel_size=2)
            standin.executor_placement(expert_flags(tp=2, dp=2))
            standin.SimStatLogger(standin_config(), path=folder / "rows")
    finally:
        for name in streams:
            del os.environ[name]
        for cls in parity._CONFIG_CLASSES:
            del cls.__getattribute__
    return sorted(
        f"{cls.__name__}.{name}"
        for cls in parity._CONFIG_CLASSES
        for name in {field.name for field in dataclasses.fields(cls)}
        | {name for name, value in vars(cls).items() if parity._is_method(value)}
        if not name.startswith("__") and (cls, name) not in read
    )


# Not registered: whole schedules


def schedules(folder: Path) -> dict[str, Any]:
    """Every call of the real and of the stand-in engine, with all its fields.

    The name of the folder ends in the number of pipeline stages, the version of
    vLLM's model runner and the seed of the random workloads.
    """

    stages, runner, seed = map(int, folder.name.split("-")[-3:])
    draw = random.Random(seed)
    workloads = [
        (budget, 8, [(request["prompt_tokens"], 3) for request in WORKLOAD["requests"]])
        for budget in BUDGETS
    ]
    while len(workloads) < 6:
        workloads.append(
            (
                draw.choice([8, 17, 32, 50, 100, 256]),
                draw.randint(1, 8),
                [(draw.randint(1, 120), draw.randint(1, 20)) for _ in range(draw.randint(3, 12))],
            )
        )

    def configured(package):
        package.reset_configuration()
        package.configure(
            config=package.SimExecutorConfig(emit_sampled_request_ids=True),
            step_sink=pipeline_sink() if stages == 2 else None,
        )
        return package.SimExecutor

    checks, steps = {}, 0
    for index, (budget, sequences, requests) in enumerate(workloads):
        flags = {
            "max_num_batched_tokens": max(budget, sequences),
            "max_num_seqs": sequences,
            "pipeline_parallel_size": stages,
        }
        real = LLMEngine.from_engine_args(
            EngineArgs(
                **engine_flags(
                    folder / str(index),
                    distributed_executor_backend=configured(adapter),
                    disable_log_stats=True,
                    **flags,
                )
            )
        )
        for number, (tokens, output) in enumerate(requests):
            real.add_request(f"req-{number}", prompt(tokens), sampling(output))
        core = real.engine_core.engine_core
        if core.scheduler.use_v2_model_runner != (runner == 2):
            raise RuntimeError(f"vLLM did not choose its model runner V{runner}")
        theirs = everything_seen(core, lambda scheduler: scheduler.kv_cache_manager.usage)
        real.engine_core.shutdown()
        with standin_vllm() as package:
            vllm_config = standin_config(**flags)
            vllm_config.use_v2_model_runner = runner == 2
            standin = StandinEngine(vllm_config, configured(package))
            for number, (tokens, output) in enumerate(requests):
                standin.add_request(f"req-{number}", range(3, 3 + tokens), output)
            ours = everything_seen(
                standin, lambda scheduler: scheduler.make_stats().kv_cache_usage
            )
        checks[f"workload{index}"] = theirs == ours
        steps += len(ours[1])
    return verdict(checks, steps=steps)


def everything_seen(core, usage) -> tuple[list[Any], list[Any]]:
    """The calls of one run with all their fields, and the steps the adapter recorded."""

    events: list[Any] = []
    observe(core.model_executor, "execute_model", events, plain)
    observe(core.model_executor, "sample_tokens", events, lambda grammar: "sample")
    update = core.scheduler.update_from_output

    def updated(*args):
        outputs = update(*args)
        scheduler = core.scheduler
        events.append([len(scheduler.running), len(scheduler.waiting), round(usage(scheduler), 12)])
        return outputs

    core.scheduler.update_from_output = updated
    while core.scheduler.has_requests() or core.batch_queue:
        events.append(core.step_fn()[1])
    executor = core.model_executor
    return events, [
        (plain(record), result.completed_at_ps)
        for record, result in zip(executor.step_records, executor.step_results, strict=True)
    ]


def plain(value: Any, name: str = "") -> Any:
    """A value of either engine without its types and without the random ids."""

    if name in ("sampling_params", "num_common_prefix_blocks"):
        return "empty in the stand-in"
    if dataclasses.is_dataclass(value):
        return {
            field.name: plain(getattr(value, field.name), field.name)
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {plain(key): plain(entry) for key, entry in value.items()}
    if isinstance(value, set | frozenset):
        return sorted(map(plain, value))
    if isinstance(value, list | tuple):
        return [plain(entry) for entry in value]
    if isinstance(value, str):
        return re.sub(r"-[0-9a-f]{8}$", "", value)
    return value


if __name__ == "__main__":
    main(
        {
            "in-process": in_process,
            "asynchronous": asynchronous,
            "types": types,
            "schedules": schedules,
        }
    )
