"""The mandatory lanes of the study: every scored family that needs no vLLM.

    python lanes.py engine|trace|long-trace FOLDER

``run_study.py`` starts each lane in its own process. The process makes vLLM and
torch unavailable before anything else is imported, whatever is installed.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.abc
import importlib.metadata
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]


class Unavailable(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        if fullname.partition(".")[0] in ("vllm", "torch"):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)


if __name__ == "__main__":
    sys.meta_path.insert(0, Unavailable())
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

import simllm.adapters
from simllm.adapters.vllm import SimExecutorConfig, virtual_stats
from simllm.adapters.vllm_standin import (
    StandinEngine,
    small_llama,
    standin_config,
    standin_vllm,
)
from simllm.backends import (
    HtsimStepSink,
    HtsimStepSinkConfig,
    SerialStepLowerer,
    SerialStepLowererConfig,
    render_step_records_goal,
)
from simllm.backends.htsim_rnic import HtsimRnicConfig, run_htsim_rnic
from simllm.backends.pipeline_step_sink import PipelineRuntimeStepSink
from simllm.compute import ModelDims, RooflineProvider
from simllm.core import RequestPhase, ScheduledRequest, StepRecord, StepResult
from simllm.core.runtime import CoarseDeviceProfile, CoarseDeviceRuntime
from simllm.goal import to_binary
from simllm.placement import declared_manifest
from simllm.traffic import render_step_goal

EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
WORKLOAD = EXPECTED["workload"]
MODEL = WORKLOAD["whole_model_geometry"]
REFERENCE = EXPECTED["engine_reference"]
STATISTICS = EXPECTED["virtual_stats"]
TRACE = EXPECTED["goal_trace"]
PLACEMENT = EXPECTED["placement"]
WIDTHS = (2, 4, 8)
BUDGETS = tuple(WORKLOAD["token_budgets"])
PROMPT_TOKENS = WORKLOAD["prompt_tokens_total"]
GENERATED_TOKENS = WORKLOAD["generation_tokens_total"]
#: the 256-step trace takes longer than the default of ten minutes
SIMULATION_TIMEOUT_S = 7200


def verdict(checks: dict[str, bool], **observed: Any) -> dict[str, Any]:
    return {"passed": bool(checks) and all(checks.values()), "checks": checks, **observed}


def isolation() -> dict[str, Any]:
    """Guard G3, to be asked when the lane is done."""

    def missing(name: str) -> bool:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            return True
        return False

    loaded = {name.partition(".")[0] for name in sys.modules}
    return verdict(
        {
            f"{name}_{what}": holds
            for name in ("vllm", "torch")
            for what, holds in (("not_loaded", name not in loaded), ("missing", missing(name)))
        }
    )


# One engine and what it leaves behind


def start(adapter, *, loggers=(), sink=None, executor=None, settings=None, **flags):
    """An engine with the four requests of the workload in its queue."""

    adapter.reset_configuration()
    adapter.configure(
        config=adapter.SimExecutorConfig(emit_sampled_request_ids=True, **(settings or {})),
        step_sink=sink,
    )
    engine = StandinEngine(
        standin_config(**flags), executor or adapter.SimExecutor, stat_loggers=loggers
    )
    for request in WORKLOAD["requests"]:
        engine.add_request(
            request["request_id"],
            range(3, 3 + request["prompt_tokens"]),
            request["output_tokens"],
        )
    return engine


def serve(adapter, *, loop="run_busy_loop", **options):
    engine = start(adapter, **options)
    getattr(engine, loop)()
    return engine


def pipeline_sink():
    reference = REFERENCE["pipeline"]
    return PipelineRuntimeStepSink(
        runtime=CoarseDeviceRuntime(CoarseDeviceProfile(rnic_rate_bps=reference["rnic_rate_bps"])),
        rank_map=tuple(reference["rank_map"]),
    )


def client_name(internal_id: str) -> str:
    return re.sub(r"-[0-9a-f]{8}$", "", internal_id)


def schedule_of(record: StepRecord) -> dict[str, list[str]]:
    return {
        "scheduled": [
            f"{client_name(entry.request_id)}:{entry.phase.value}:{entry.num_new_tokens}:"
            f"{entry.context_length}"
            for entry in record.scheduled
        ],
        "sampled": [client_name(name) for name in record.sampled_request_ids or ()],
        "finished": [client_name(name) for name in record.finished_request_ids],
    }


def rows_of(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def finished_in(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The finished requests of a statistics file, in the form of the expectations."""

    return {
        client_name(request["request_id"]): {
            name: request[name]
            for name in ("ttft_ps", "tpot_ps", "end_to_end_ps", "generation_tokens")
        }
        for row in rows
        for request in row["finished_requests"]
    }


def totals_of(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        name: sum(row[name] for row in rows)
        for name in (
            "prompt_tokens",
            "generation_tokens",
            "frontend_prompt_tokens",
            "frontend_generation_tokens",
        )
    }


def early_releases(executor) -> int:
    """Steps that were released before the previous one completed."""

    return sum(
        record.virtual_time_ps < before.completed_at_ps
        for before, record in zip(executor.step_results, executor.step_records[1:], strict=False)
    )


def observe(owner, name, events, describe):
    """Note every call of a method, by its first argument."""

    original = getattr(owner, name)

    def call(first, *args, **kwargs):
        events.append(describe(first))
        return original(first, *args, **kwargs)

    setattr(owner, name, call)


# Family H: the stand-in engine


def initialization(adapter):
    calls: list[str] = []

    class Observed(adapter.SimExecutor):
        def collective_rpc(self, method, *args, **kwargs):
            calls.append(method)
            return super().collective_rpc(method, *args, **kwargs)

    engine = start(adapter, executor=Observed)
    construction = list(calls)
    tasks = list(engine.model_executor.supported_tasks)
    afterwards = calls[len(construction) :]
    blocks = engine.vllm_config.cache_config.num_gpu_blocks
    return verdict(
        {
            "init_rpc_order": construction == REFERENCE["init_rpc_order"],
            "supported_tasks_rpc": afterwards == REFERENCE["supported_tasks_rpc"],
            "num_gpu_blocks": blocks == WORKLOAD["num_gpu_blocks"],
        },
        init_rpc_order=construction,
        supported_tasks=tasks,
        num_gpu_blocks=blocks,
    )


def single_stage(adapter):
    checks, steps, overlaps = {}, {}, 0
    for budget in BUDGETS:
        expected = REFERENCE["single_stage_steps"][str(budget)]
        for loop, missing in (("run_busy_loop", 0), ("run", 1)):
            executor = serve(adapter, loop=loop, max_num_batched_tokens=budget).model_executor
            name = f"budget{budget}-{loop}"
            checks[name] = [schedule_of(record) for record in executor.step_records] == expected[
                : len(expected) - missing
            ]
            steps[name] = len(executor.step_records)
            overlaps += early_releases(executor)
    return verdict(checks, recorded_steps=steps, early_releases=overlaps)


def two_stages(adapter):
    checks, observed = {}, {}
    for budget in BUDGETS:
        engine = start(
            adapter, sink=pipeline_sink(), max_num_batched_tokens=budget, pipeline_parallel_size=2
        )
        executor, scheduler = engine.model_executor, engine.scheduler
        events: list[str] = []
        observe(
            executor,
            "execute_model",
            events,
            lambda step: f"execute:{step.total_num_scheduled_tokens}",
        )
        observe(executor, "sample_tokens", events, lambda grammar: "sample")
        observe(
            scheduler,
            "update_from_output",
            events,
            lambda step: f"update:{step.total_num_scheduled_tokens}",
        )
        returns = []
        while scheduler.has_requests() or engine.batch_queue:
            outputs, executed = engine.step_fn()
            returns.append(
                ["none" if outputs is None else "outputs", "executed" if executed else "idle"]
            )
        steps = [
            {
                "release_ps": record.virtual_time_ps,
                **schedule_of(record),
                "latency_ps": result.step_latency_ps,
                "completed_at_ps": result.completed_at_ps,
            }
            for record, result in zip(executor.step_records, executor.step_results, strict=True)
        ]
        expected = REFERENCE["pipeline"]["budgets"][str(budget)]
        name = f"budget{budget}"
        checks[f"{name}-events"] = events == expected["events"]
        checks[f"{name}-returns"] = returns == expected["returns"]
        checks[f"{name}-steps"] = steps == expected["steps"]
        observed[name] = {
            "events": len(events),
            "steps": len(steps),
            "completed_ps": steps[-1]["completed_at_ps"],
            "early_releases": early_releases(executor),
        }
    return verdict(checks, observed=observed)


def environment():
    before, outside = dict(sys.modules), simllm.adapters.vllm

    def restored() -> bool:
        return (
            simllm.adapters.vllm is outside
            and all(sys.modules.get(name) is module for name, module in before.items())
            and not any(
                name.startswith(("vllm", "simllm.adapters.vllm"))
                for name in sys.modules.keys() - before.keys()
            )
        )

    checks = {}
    with standin_vllm() as first:
        checks["replaced_inside"] = first is not outside and "vllm" in sys.modules
    checks["restored"] = restored()
    try:
        with standin_vllm():
            raise LookupError
    except LookupError:
        checks["restored_after_an_exception"] = restored()
    with standin_vllm() as second:
        steps = len(serve(second).model_executor.step_records)
    checks["second_use_runs"] = steps == len(REFERENCE["single_stage_steps"]["128"])
    checks["restored_after_the_second_use"] = restored()
    try:
        outside.SimExecutor(standin_config())
        message = "no error"
    except ImportError as error:
        message = str(error)
    checks["outside_it_the_executor_asks_for_vllm"] = message.startswith(
        "simllm.adapters.vllm requires vLLM v0.27.1 installed"
    )
    return verdict(checks)


# Family S: statistics in virtual time


def latencies(adapter, folder: Path):
    """S1 and S2 over widths, budgets and both engine loops."""

    exact, sums, requests = {}, {}, {}
    for (cell, expected), loop in product(STATISTICS["cells"].items(), ("run_busy_loop", "run")):
        width, budget = map(int, re.fullmatch(r"tp(\d+)-budget(\d+)", cell).groups())
        path = folder / f"{cell}-{loop}.jsonl"
        executor = serve(
            adapter,
            loop=loop,
            loggers=[partial(adapter.SimStatLogger, path=path)],
            max_num_batched_tokens=budget,
            tensor_parallel_size=width,
        ).model_executor
        rows = rows_of(path)
        latency_ps = [result.step_latency_ps for result in executor.step_results]
        exact[f"{cell}-{loop}"] = (
            finished_in(rows) == expected["requests"]
            and {token["ttft_origin"] for row in rows for token in row["first_tokens"]}
            == {STATISTICS["ttft_origin"]}
            and latency_ps == expected["step_latency_ps"][: len(latency_ps)]
        )
        sampled = sum(len(record.sampled_request_ids) for record in executor.step_records)
        sums[f"{cell}-{loop}"] = list(totals_of(rows).values()) == [
            PROMPT_TOKENS,
            GENERATED_TOKENS,
            PROMPT_TOKENS,
            sampled,
        ]
        requests[cell] = finished_in(rows)
    return verdict(exact, requests=requests), verdict(sums, totals=totals_of(rows))


def two_sources(adapter, folder: Path):
    checks = {}
    for width, budget in product(WIDTHS, BUDGETS):
        name = f"tp{width}-budget{budget}"
        records, results = folder / f"{name}.records", folder / f"{name}.results"
        paths = [folder / f"{name}.executor", folder / f"{name}.streams"]
        serve(
            adapter,
            loggers=[
                partial(adapter.SimStatLogger, path=paths[0]),
                partial(
                    adapter.SimStatLogger,
                    path=paths[1],
                    source=adapter.StreamStepSource(records, results),
                ),
            ],
            settings={"step_records_path": str(records), "step_results_path": str(results)},
            max_num_batched_tokens=budget,
            tensor_parallel_size=width,
        )
        checks[name] = paths[0].read_bytes() == paths[1].read_bytes() != b""
    return verdict(checks)


def cadence(adapter, folder: Path):
    checks, counts = {}, {}
    for budget in BUDGETS:
        contents = []
        for every in (1, 2, 1000):
            engine = start(adapter, max_num_batched_tokens=budget, tensor_parallel_size=4)
            path = folder / f"budget{budget}-every{every}"
            stat_logger = adapter.SimStatLogger(engine.vllm_config, path=path)
            steps = 0
            while engine.scheduler.has_requests():
                engine.step_fn()
                steps += 1
                if steps % every == 0:
                    stat_logger.record(engine.scheduler.make_stats(), None)
            stat_logger.record(engine.scheduler.make_stats(), None)
            rows = rows_of(path)
            gaps = defaultdict(list)
            for row in rows:
                for name, values in row["inter_token_latencies_ps"].items():
                    gaps[name] += values
            contents.append(
                (
                    totals_of(rows),
                    [token for row in rows for token in row["first_tokens"]],
                    gaps,
                    finished_in(rows),
                    (rows[0]["started_at_ps"], rows[-1]["ended_at_ps"]),
                )
            )
            counts[f"budget{budget}-every{every}"] = len(rows)
        checks[f"budget{budget}-equal"] = contents[0] == contents[1] == contents[2]
        checks[f"budget{budget}-values"] = (
            contents[0][3] == STATISTICS["cells"][f"tp4-budget{budget}"]["requests"]
        )
    return verdict(checks, rows=counts)


def clock_modes(adapter, folder: Path):
    checks = {}
    for budget in BUDGETS:
        written = []
        for mode in ("virtual", "paced"):
            path = folder / f"budget{budget}-{mode}"
            serve(
                adapter,
                loggers=[partial(adapter.SimStatLogger, path=path)],
                settings={"mode": mode},
                max_num_batched_tokens=budget,
                tensor_parallel_size=4,
            )
            written.append(path.read_bytes())
        checks[f"budget{budget}"] = written[0] == written[1] != b""
    return verdict(checks)


def switched_off(adapter, folder: Path):
    """S6 within this tree; ``off_path.py`` compares with the earlier adapter."""

    runs = {}
    for name in ("off", "on"):
        here = folder / name
        settings = {"step_records_path": str(here / "records")}
        loggers = []
        if name == "on":
            settings["step_results_path"] = str(here / "results")
            loggers = [partial(adapter.SimStatLogger, path=here / "rows")]
        engine = serve(
            adapter,
            loggers=loggers,
            settings=settings,
            max_num_batched_tokens=32,
            tensor_parallel_size=4,
        )
        runs[name] = ((here / "records").read_bytes(), engine.model_executor.step_results)

    def offered():
        found = importlib.metadata.entry_points(group="vllm.stat_logger_plugins")
        return [entry.value for entry in found]

    finders = list(sys.meta_path)
    try:
        virtual_stats.register_virtual_stats()
        without = offered()
        untouched = sys.meta_path == finders
        os.environ[virtual_stats.VIRTUAL_STATS_ENV] = str(folder / "unused")
        virtual_stats.register_virtual_stats()
        when_asked = offered()
    finally:
        os.environ.pop(virtual_stats.VIRTUAL_STATS_ENV, None)
        sys.meta_path[:] = finders
    return verdict(
        {
            "same_records_and_results": runs["off"] == runs["on"],
            "no_file_unasked": [path.name for path in (folder / "off").iterdir()] == ["records"],
            "no_plugin_unasked": without == [] and untouched,
            "a_plugin_when_asked": when_asked
            == ["simllm.adapters.vllm.stat_logger:SimStatLogger"],
        }
    )


# Family M: the declared placement


def expert_flags(*, tp, pp=1, dp=1):
    vllm_config = standin_config(
        hf_config=small_llama(
            architectures=["GraniteMoeForCausalLM"], num_local_experts=32, num_experts_per_tok=8
        ),
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        data_parallel_size=dp,
    )
    vllm_config.parallel_config.enable_expert_parallel = True
    vllm_config.parallel_config.all2all_backend = "deepep_high_throughput"
    return vllm_config


def placement_grid(adapter, folder: Path):
    same_bytes, same_formula = {}, {}
    grid = PLACEMENT["grid"]
    for tp, pp, dp in product(grid["tp"], grid["pp"], grid["dp"]):
        name = f"tp{tp}-pp{pp}-dp{dp}"
        manifest = adapter.declared_manifest_from_vllm_config(
            standin_config(
                tensor_parallel_size=tp, pipeline_parallel_size=pp, data_parallel_size=dp
            )
        )
        by_hand = declared_manifest(tp=tp, pp=pp, dp=dp)
        same_bytes[name] = (
            manifest.save(folder / f"{name}.derived").read_bytes()
            == by_hand.save(folder / f"{name}.declared").read_bytes()
        )

        def rank_of(replica, stage, member, tp=tp, pp=pp):
            return (replica * pp + stage) * tp + member

        expected = {
            rank_of(replica, stage, member): (
                f"node-{rank_of(replica, stage, member) // 8}",
                rank_of(replica, stage, member) % 8,
                {
                    "tp": [rank_of(replica, stage, other) for other in range(tp)],
                    "pp": [rank_of(replica, other, member) for other in range(pp)],
                    "dp": [rank_of(other, stage, member) for other in range(dp)],
                },
            )
            for replica, stage, member in product(range(dp), range(pp), range(tp))
        }
        same_formula[name] = expected == {
            rank.global_rank: (
                rank.hostname,
                rank.local_rank,
                {name: list(group.global_ranks) for name, group in rank.groups.items()},
            )
            for rank in manifest.ranks
        }
    return verdict(same_bytes), verdict(same_formula)


def locality(adapter, folder: Path):
    """M3 and M4: a network sink built from the flags, and from nothing else."""

    checks, splits, geometry = {}, [], {}
    for case in PLACEMENT["decode_step_locality"]:
        width, gpus = case["tp"], case["gpus_per_node"]
        received = []

        def build(placement, received=received, workdir=folder / f"tp{width}-{gpus}gpus"):
            received.append(placement)
            return HtsimStepSink(
                HtsimStepSinkConfig(
                    profile="rnic-nn-fluid",
                    tp_ranks=placement.tp_ranks,
                    dims=placement.dims,
                    placement_manifest=placement.manifest,
                    workdir=workdir,
                )
            )

        executor = serve(
            adapter,
            loop="run",
            sink=adapter.StepSinkFromPlacement(build),
            settings={"gpus_per_node": gpus},
            tensor_parallel_size=width,
        ).model_executor
        # the first step reads the prompts, the two after it write four tokens each
        decode = [
            {
                "tp": width,
                "gpus_per_node": gpus,
                "fabric_bytes": outcome.fabric_directed_bytes,
                "nvlink_bytes": outcome.nvlink_directed_bytes,
            }
            for outcome in executor.step_sink.locality_outcomes[1:]
        ]
        checks[f"tp{width}-{gpus}gpus"] = decode == [case, case] and all(
            split["fabric_bytes"] + split["nvlink_bytes"] == 16 * (width - 1) * 32_768
            for split in decode
        )
        splits.append(decode[0])
        [placement] = received
        geometry[f"tp{width}"] = {
            "tp_ranks": list(placement.tp_ranks),
            "world_size": len(placement.manifest.ranks),
            "heads_per_rank": placement.dims.num_heads,
            "kv_heads_per_rank": placement.dims.num_kv_heads,
            "intermediate_size_per_rank": placement.dims.intermediate_size,
        }
    follows = {
        f"tp{width}": geometry[f"tp{width}"]
        == {
            "tp_ranks": list(range(width)),
            "world_size": width,
            "heads_per_rank": MODEL["num_heads"] // width,
            "kv_heads_per_rank": MODEL["num_kv_heads"] // width,
            "intermediate_size_per_rank": MODEL["intermediate_size"] // width,
        }
        for width in WIDTHS
    }
    return verdict(checks, decode_step=splits), verdict(follows, received=geometry)


def expert_groups(adapter):
    checks = {}
    for case in PLACEMENT["expert_groups"]:
        placement = adapter.executor_placement(
            expert_flags(tp=case["tp"], pp=case["pp"], dp=case["dp"])
        )
        checks[f"tp{case['tp']}-pp{case['pp']}-dp{case['dp']}"] = (
            list(placement.manifest.group_ranks(0, "ep"))
            == list(placement.ep_ranks)
            == case["ep_group_of_rank_0"]
        )
    return verdict(checks)


# Refusals


def refused(kind, words, action, *, without=()) -> bool:
    """The action raises this error, and its message has these words."""

    try:
        action()
    except kind as error:
        message = str(error)
        return all(word in message for word in words) and not any(
            word in message for word in without
        )
    return False


def adapter_refusals(adapter, folder: Path):
    """R1 and R5 to R8, in an environment where no executor has run yet."""

    records, results = virtual_stats.STEP_RECORDS_ENV, virtual_stats.STEP_RESULTS_ENV

    def stat_logger(*given, **parallel):
        def action():
            vllm_config = standin_config()
            for flag, value in parallel.items():
                setattr(vllm_config.parallel_config, flag, value)
            os.environ.update({name: str(folder / name) for name in given})
            try:
                adapter.SimStatLogger(vllm_config, path=folder / "rows")
            finally:
                for name in given:
                    del os.environ[name]

        return action

    def pipeline_export():
        engine = serve(adapter, loop="run", sink=pipeline_sink(), pipeline_parallel_size=2)
        engine.model_executor.render_goal_trace()

    unresolved = adapter.StepSinkFromPlacement(lambda placement: None)
    empty = StepRecord(step_index=0, virtual_time_ps=0)
    return {
        "R5": verdict(
            {
                "neither": refused(ValueError, [records, results], stat_logger()),
                "records_only": refused(
                    ValueError, [results], stat_logger(records), without=[records]
                ),
                "results_only": refused(
                    ValueError, [records], stat_logger(results), without=[results]
                ),
            }
        ),
        "R6": verdict(
            {
                "two_replicas": refused(
                    ValueError,
                    ["2 data-parallel replicas"],
                    stat_logger(records, results, data_parallel_size=2),
                )
            }
        ),
        "R7": verdict(
            {
                "unresolved": refused(RuntimeError, ["no sink yet"], lambda: unresolved(empty)),
                "not_callable": refused(
                    TypeError, ["must return a step sink"], lambda: start(adapter, sink=unresolved)
                ),
            }
        ),
        "R8": verdict(
            {
                "setting": refused(
                    ValueError,
                    ["SIMLLM_VLLM_GPUS_PER_NODE"],
                    lambda: adapter.SimExecutorConfig(gpus_per_node=0),
                ),
                "function": refused(
                    ValueError,
                    ["gpus_per_node"],
                    lambda: adapter.declared_manifest_from_vllm_config(
                        standin_config(), gpus_per_node=0
                    ),
                ),
            }
        ),
        "R1": verdict(
            {"two_stages": refused(NotImplementedError, ["VLLM-53"], pipeline_export)}
        ),
    }


def engine_lane(folder: Path) -> dict[str, Any]:
    def room(name: str) -> Path:
        path = folder / name
        path.mkdir()
        return path

    families: dict[str, Any] = {}
    with standin_vllm() as adapter:
        refusals = adapter_refusals(adapter, room("R"))
    with standin_vllm() as adapter:
        families["H1"] = initialization(adapter)
        families["H2"] = single_stage(adapter)
        families["H3"] = two_stages(adapter)
        families["S1"], families["S2"] = latencies(adapter, room("S1"))
        families["S3"] = two_sources(adapter, room("S3"))
        families["S4"] = cadence(adapter, room("S4"))
        families["S5"] = clock_modes(adapter, room("S5"))
        families["S6"] = switched_off(adapter, room("S6"))
        families["M1"], families["M2"] = placement_grid(adapter, room("M1"))
        families["M3"], families["M4"] = locality(adapter, room("M3"))
        families["M5"] = expert_groups(adapter)
    families["H4"] = environment()
    return {"families": families, "refusal_controls": refusals, "isolation": isolation()}


# Family T: the offline trace


def lowerer_config(width: int) -> SerialStepLowererConfig:
    return SerialStepLowererConfig(
        dims=ModelDims(
            **{
                **MODEL,
                "intermediate_size": MODEL["intermediate_size"] // width,
                "num_heads": MODEL["num_heads"] // width,
                "num_kv_heads": MODEL["num_kv_heads"] // width,
            }
        ),
        tp_ranks=tuple(range(width)),
        provider=RooflineProvider(efficiency=WORKLOAD["roofline_efficiency"]),
        gpu=SimExecutorConfig(gpu=WORKLOAD["gpu"]).gpu_spec(),
    )


def recorded_steps(budget: int) -> list[StepRecord]:
    """The steps that do something in the recorded schedule of the pinned engine."""

    records = []
    for index, step in enumerate(REFERENCE["single_stage_steps"][str(budget)]):
        if not step["scheduled"]:
            continue
        scheduled = []
        for entry in step["scheduled"]:
            name, phase, new_tokens, context = entry.split(":")
            scheduled.append(
                ScheduledRequest(
                    request_id=name,
                    phase=RequestPhase(phase),
                    num_new_tokens=int(new_tokens),
                    context_length=int(context),
                )
            )
        records.append(
            StepRecord(
                step_index=index,
                virtual_time_ps=0,
                scheduled=scheduled,
                finished_request_ids=step["finished"],
                num_sampled=len(step["sampled"]),
                sampled_request_ids=step["sampled"],
            )
        )
    return records


def layer_calc_ns(record: StepRecord, width: int) -> list[int]:
    return list(SerialStepLowerer(lowerer_config(width)).timing(record).layer_calc_ns)


def compute_ps(records: list[StepRecord], width: int) -> int:
    return 1000 * sum(sum(layer_calc_ns(record, width)) for record in records)


def alone(record: StepRecord, width: int):
    """The trace of one step from the existing renderer."""

    lowering = lowerer_config(width)
    return render_step_goal(
        record, lowering.dims, lowering.tp_ranks, layer_calc_ns(record, width)
    )


@dataclasses.dataclass(frozen=True)
class Simulated:
    completed_ps: int
    flows: list[Any]


def simulate(folder: Path, name: str, trace, profile: str, rate_gbps: int) -> Simulated:
    goal = trace.write(folder / f"{name}.goal")
    result = run_htsim_rnic(
        HtsimRnicConfig(
            goal_bin=to_binary(goal),
            profile=profile,
            linkspeed_bps=rate_gbps * 10**9,
            completion_csv=goal.with_suffix(".csv"),
        ),
        timeout_s=SIMULATION_TIMEOUT_S,
    )
    if not result.quiescent:
        raise RuntimeError(f"{name}: the network did not come to rest")
    # the trace's own completion is rounded down to nanoseconds, a flow's is not
    completed = max(
        (flow.completion_time_ps for flow in result.flows),
        default=result.goal_completion_time_ps,
    )
    return Simulated(completed, result.flows)


def step_completions(export, simulated: Simulated) -> list[int]:
    """The last completion in the tag block of each step, counted here."""

    last = [
        max(
            flow.completion_time_ps
            for flow in simulated.flows
            if block.first_tag <= flow.tag <= block.last_tag
        )
        for block in export.blocks
    ]
    if last != list(export.step_completions_ps(simulated.flows).values()):
        raise RuntimeError("the export assigns the flows to other steps")
    return last


def with_releases(records, release_ps, latency_ps):
    records = [
        dataclasses.replace(record, virtual_time_ps=release)
        for record, release in zip(records, release_ps, strict=True)
    ]
    return records, [
        StepResult(record.step_index, latency, record.virtual_time_ps + latency)
        for record, latency in zip(records, latency_ps, strict=True)
    ]


def bound(name, records, width, completed_ps, parts_ps, timer_ps=0) -> dict[str, Any]:
    rounds = 4 * MODEL["num_layers"] * (width - 1) * len(records)
    floor = compute_ps(records, width) + TRACE["propagation_ps"] * rounds
    ceiling = sum(parts_ps) + timer_ps
    return {
        "trace": name,
        "floor_ps": floor,
        "completed_ps": completed_ps,
        "ceiling_ps": ceiling,
        "inside": floor <= completed_ps <= ceiling,
    }


def trace_lane(folder: Path) -> dict[str, Any]:
    """Every trace family except the long trace, which takes minutes."""

    whole, chunked = recorded_steps(128), recorded_steps(32)
    exports: dict[str, Any] = {}
    jobs: dict[str, tuple[Any, str, int]] = {}

    def add(name, records, cell, *, results=None, profile=None, steps_too=True):
        network = (profile or cell.get("profile", "rnic-nn-fluid"), cell.get("rate_gbps", 400))
        lowering = lowerer_config(cell["tp"])
        exports[name] = render_step_records_goal(records, lowering, results=results)
        jobs[name] = (exports[name].trace, *network)
        for index, record in enumerate(records if steps_too else []):
            # the single-step renderer refuses a step without a message
            single = (
                alone(record, cell["tp"])
                if cell["tp"] > 1
                else render_step_records_goal([record], lowering).trace
            )
            jobs[f"{name}-step{index}"] = (single, *network)

    names = {
        (cell["tp"], cell["rate_gbps"], cell["profile"]): (
            f"tp{cell['tp']}-{cell['rate_gbps']}g-{cell['profile']}"
        )
        for cell in TRACE["cells"]
    }
    for cell, name in zip(TRACE["cells"], names.values(), strict=True):
        add(name, whole, cell)
    fluid, compute_only = TRACE["chunked_fluid_cell"], TRACE["compute_only"]
    for profile in ("rnic-nn-fluid", "rnic-nn"):
        add(f"chunked-{profile}", chunked, fluid, profile=profile)
    add("compute-only", whole, compute_only)
    recording_ps = STATISTICS["cells"]["tp4-budget128"]["step_latency_ps"][:3]
    for case in TRACE["release_cases"]:
        records, results = with_releases(whole, case["release_ps"], recording_ps)
        add(case["case"], records, case, results=results, steps_too=False)

    began = time.perf_counter()
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        futures = {
            name: pool.submit(simulate, folder, name, *job) for name, job in jobs.items()
        }
        done = {name: future.result() for name, future in futures.items()}
    seconds = time.perf_counter() - began
    (folder / "timing.json").write_text(
        json.dumps({"network_runs": len(jobs), "network_runs_s": seconds}), encoding="utf-8"
    )

    def parts_of(name):
        return [
            done[f"{name}-step{index}"].completed_ps
            for index in range(len(exports[name].blocks))
        ]

    bounds: list[dict[str, Any]] = []
    exact, summed, per_step, cells = {}, {}, {}, []
    for cell, name in zip(TRACE["cells"], names.values(), strict=True):
        parts, completed = parts_of(name), done[name].completed_ps
        completions = step_completions(exports[name], done[name])
        exact[name] = completed == cell["completed_ps"][-1]
        summed[name] = completed == sum(parts) and parts == cell["step_ps"]
        per_step[name] = completions == cell["completed_ps"]
        bounds.append(bound(name, whole, cell["tp"], completed, parts))
        cells.append(
            {
                **{key: cell[key] for key in ("tp", "rate_gbps", "profile")},
                "step_ps": parts,
                "completed_ps": completions,
                "compute_ps": compute_ps(whole, cell["tp"]),
            }
        )
    chunked_runs = {}
    for profile in ("rnic-nn-fluid", "rnic-nn"):
        name = f"chunked-{profile}"
        parts, completed = parts_of(name), done[name].completed_ps
        summed[name] = completed == sum(parts)
        bounds.append(bound(name, chunked, fluid["tp"], completed, parts))
        chunked_runs[profile] = {
            "step_ps": parts,
            "completed_ps": step_completions(exports[name], done[name]),
        }
    silent = done["compute-only"]
    bounds.append(
        bound("compute-only", whole, 1, silent.completed_ps, parts_of("compute-only"))
    )

    release_checks, release_runs = {}, {}
    for case in TRACE["release_cases"]:
        name = case["case"]
        timers = [block.release_ns for block in exports[name].blocks]
        completions = step_completions(exports[name], done[name])
        release_checks[name] = timers == case["timer_ns"] and completions == case["completed_ps"]
        release_runs[name] = {"timer_ns": timers, "completed_ps": completions}
        bounds.append(
            bound(
                name,
                whole,
                case["tp"],
                done[name].completed_ps,
                parts_of(names[case["tp"], case["rate_gbps"], case["profile"]]),
                1000 * max(timer or 0 for timer in timers),
            )
        )
    without_results = render_step_records_goal(whole, lowerer_config(4)).trace.render()
    release_checks["no_gap_is_byte_identical"] = (
        exports["no_gap"].trace.render() == without_results
    )
    return {
        "families": {
            "T1": verdict(exact, cells=cells),
            "T2": verdict(summed, chunked=chunked_runs),
            "T3": verdict(per_step),
            "T4": verdict(
                {
                    "chunked_steps": chunked_runs["rnic-nn-fluid"]["step_ps"] == fluid["step_ps"],
                    "chunked_completions": chunked_runs["rnic-nn-fluid"]["completed_ps"]
                    == fluid["completed_ps"],
                    "compute_only_has_no_message": not silent.flows,
                    "compute_only": silent.completed_ps == compute_only["completed_ps"][-1],
                },
                compute_only_ps=silent.completed_ps,
            ),
            "T5": verdict(release_checks, cases=release_runs),
            "T6": verdict(
                {
                    f"tp{width}-step{index}": render_step_records_goal(
                        [record], lowerer_config(width)
                    ).trace.render()
                    == alone(record, width).render()
                    for width in WIDTHS
                    for index, record in enumerate(whole)
                }
            ),
            "T8": conserved(whole, chunked),
        },
        "bounds": bounds,
        "refusal_controls": export_refusals(whole),
        "isolation": isolation(),
    }


def conserved(whole, chunked):
    """T8: a joined trace is the sum of its steps, and every step has its own tags."""

    checks = {}
    for width, (budget, records) in product(WIDTHS, ((128, whole), (32, chunked))):
        export = render_step_records_goal(records, lowerer_config(width))
        singles = [alone(record, width) for record in records]
        size = TRACE["per_step_size"][f"tp{width}"]
        tags = [
            {
                message.tag
                for message in export.trace.messages
                if block.first_tag <= message.tag <= block.last_tag
            }
            for block in export.blocks
        ]
        everything = {message.tag for message in export.trace.messages}
        name = f"tp{width}-budget{budget}"
        checks[f"{name}-operations"] = (
            len(export.trace.operations)
            == sum(len(single.operations) for single in singles)
            == size["operations"] * len(records)
        )
        checks[f"{name}-messages"] = (
            len(export.trace.messages)
            == sum(len(single.messages) for single in singles)
            == size["messages"] * len(records)
        )
        checks[f"{name}-bytes"] = sum(
            message.payload_bytes for message in export.trace.messages
        ) == sum(message.payload_bytes for single in singles for message in single.messages)
        checks[f"{name}-tags"] = all(tags) and sum(map(len, tags)) == len(everything)
        checks[f"{name}-blocks"] = [
            (block.operation_count, block.message_count, block.payload_bytes)
            for block in export.blocks
        ] == [
            (
                len(single.operations),
                len(single.messages),
                sum(message.payload_bytes for message in single.messages),
            )
            for single in singles
        ]
    return verdict(checks)


def export_refusals(whole):
    """R2 to R4."""

    empty = StepRecord(step_index=9, virtual_time_ps=0)
    records, results = with_releases(whole, (0, 10, 20), (10, 10, 10))
    late = dataclasses.replace(records[0], virtual_time_ps=11)

    def export(some_records, some_results=None):
        return lambda: render_step_records_goal(
            some_records, lowerer_config(2), results=some_results
        )

    return {
        "R2": verdict(
            {
                "no_records": refused(ValueError, ["no step"], export([])),
                "empty_steps_only": refused(ValueError, ["no step"], export([empty])),
            }
        ),
        "R3": verdict(
            {
                "decreasing": refused(ValueError, ["must increase"], export(whole[::-1])),
                "repeated": refused(ValueError, ["must increase"], export([whole[0]] * 2)),
            }
        ),
        "R4": verdict(
            {
                "number": refused(ValueError, ["2 results"], export(records, results[:2])),
                "step_index": refused(
                    ValueError, ["belongs to step"], export(records, results[::-1])
                ),
                "before_release": refused(
                    ValueError, ["before its release"], export([late], results[:1])
                ),
            }
        ),
    }


def long_trace_lane(folder: Path) -> dict[str, Any]:
    long = TRACE["long_trace"]
    network = (long["profile"], long["rate_gbps"])
    decode = [
        dataclasses.replace(recorded_steps(128)[1], step_index=index)
        for index in range(long["steps"])
    ]
    began = time.perf_counter()
    export = render_step_records_goal(decode, lowerer_config(long["tp"]))
    rendered = time.perf_counter()
    single = simulate(folder, "single", alone(decode[0], long["tp"]), *network)
    simulated = simulate(folder, "long", export.trace, *network)
    (folder / "timing.json").write_text(
        json.dumps(
            {"render_s": rendered - began, "network_run_s": time.perf_counter() - rendered}
        ),
        encoding="utf-8",
    )
    observed = {
        "operations": len(export.trace.operations),
        "messages": len(export.trace.messages),
        "completed_ps": simulated.completed_ps,
    }
    return {
        "families": {
            "T7": verdict(
                {
                    **{name: value == long[name] for name, value in observed.items()},
                    "step_ps": single.completed_ps == long["step_ps"],
                    "exactly_256_times_one_step": simulated.completed_ps
                    == long["steps"] * single.completed_ps,
                },
                step_ps=single.completed_ps,
                **observed,
            )
        },
        "bounds": [
            bound(
                "long",
                decode,
                long["tp"],
                simulated.completed_ps,
                [single.completed_ps] * long["steps"],
            )
        ],
        "refusal_controls": {},
        "isolation": isolation(),
    }


LANES = {"engine": engine_lane, "trace": trace_lane, "long-trace": long_trace_lane}


def main(lanes: dict[str, Any]) -> None:
    lane, folder = sys.argv[1], Path(sys.argv[2])
    folder.mkdir(parents=True)
    answer = json.dumps(lanes[lane](folder), indent=2, sort_keys=True)
    (folder / "answer.json").write_text(answer, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(LANES)
