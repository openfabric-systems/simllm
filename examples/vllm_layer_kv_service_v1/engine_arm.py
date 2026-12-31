"""Run one engine of the study and write down what its KV cache saw.

    python engine_arm.py JOB.json

A job names a cell and an arm. In the arm ``native`` vLLM's own CPU worker runs the model with
random weights, and this program listens to the calls of its attention backend. In the arm
``simulated`` ``SimWorker`` runs with the packages in ``packages``. Both play the same requests
and return the same token, so their schedulers do the same.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import predict

POOL = "vllm-kv"
#: an engine in this process, offline, that keeps the names of its requests
SETTINGS = {
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "TORCHDYNAMO_DISABLE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": "1",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_LOGGING_LEVEL": "ERROR",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_PLUGINS": "",
    "VLLM_USE_V2_MODEL_RUNNER": "0",
}
NATIVE_SETTINGS = {
    "OMP_NUM_THREADS": "2",
    "VLLM_CPU_KVCACHE_SPACE": "4",
    "VLLM_CPU_OMP_THREADS_BIND": "nobind",
}
SIMULATED_SETTINGS = {
    "SIMLLM_VLLM_MODE": "virtual",
    "SIMLLM_VLLM_WORKER_MODE": "skeleton",
    "VLLM_TARGET_DEVICE": "cpu",
}


def engine_options(job: dict[str, Any]) -> dict[str, Any]:
    engine = job["cell"]["engine"]
    return {
        "model": job["model"],
        "skip_tokenizer_init": True,
        "enforce_eager": True,
        "dtype": "bfloat16",
        "max_model_len": engine["max_model_len"],
        "max_num_seqs": engine["max_requests"],
        "max_num_batched_tokens": engine["budget"],
        "block_size": engine["block_tokens"],
        "num_gpu_blocks_override": engine["num_blocks"],
        "enable_prefix_caching": engine["prefix_caching"],
        "enable_chunked_prefill": engine["chunked"],
        "long_prefill_token_threshold": engine["long_prefill_threshold"],
        "disable_log_stats": True,
        "async_scheduling": False,
    } | job.get("engine_options", {})


def play(llm: Any, cell: dict[str, Any], **sampling: Any) -> int:
    """Send the requests of a cell and return the number of steps that had work."""

    from vllm import SamplingParams

    core = llm.llm_engine
    pending = sorted(cell["requests"], key=lambda item: item["before_step"])
    steps = 0
    while pending or core.has_unfinished_requests():
        while pending and (
            pending[0]["before_step"] <= steps or not core.has_unfinished_requests()
        ):
            item = pending.pop(0)
            core.add_request(
                item["name"],
                {"prompt_token_ids": predict.prompt_tokens(item["prompt"])},
                SamplingParams(
                    temperature=0.0,
                    max_tokens=item["outputs"],
                    ignore_eos=True,
                    detokenize=False,
                    **sampling,
                ),
            )
        core.step()
        steps += 1
    # the scheduler names the last finished requests in a step without work
    core.step()
    return steps


def engine_identity() -> dict[str, Any]:
    """Return the version of vLLM and the digests of the sources that the study rests on."""

    import vllm

    root = Path(vllm.__file__).parent
    frozen = json.loads(
        Path(__file__).with_name("expectations.json").read_text(encoding="utf-8")
    )["engine_sources_sha256"]
    return {
        "version": vllm.__version__.split("+")[0],
        "sources_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in frozen
        },
    }


# vLLM's own CPU worker


def native(job: dict[str, Any], out: Path) -> dict[str, Any]:
    os.environ.update(NATIVE_SETTINGS)
    from vllm import LLM
    from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackendImpl as Backend
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner as Runner

    size = job["cell"]["engine"]["block_tokens"]
    layers = job["cell"]["shape"]["layers"]
    steps: list[dict[str, Any]] = []
    prepare, write, attend = Runner._prepare_inputs, Backend.do_kv_cache_update, Backend.forward

    def seen_prepare(self, scheduler_output, *rest, **named):
        steps.append(
            {
                "batch": list(self.input_batch.req_ids),
                "new": dict(scheduler_output.num_scheduled_tokens),
                "calls": [],
            }
        )
        return prepare(self, scheduler_output, *rest, **named)

    def layer_of(layer) -> int:
        return int(layer.layer_name.split(".layers.")[1].split(".")[0])

    def seen_write(self, layer, key, value, kv_cache, slot_mapping):
        if steps:
            steps[-1]["calls"].append(("write", layer_of(layer), slot_mapping.tolist()))
        return write(self, layer, key, value, kv_cache, slot_mapping)

    def seen_attend(self, layer, query, key, value, kv_cache, attention, *rest, **named):
        if steps and attention is not None:
            seen = (attention.seq_lens.tolist(), attention.block_table.tolist())
            steps[-1]["calls"].append(("read", layer_of(layer), seen))
        return attend(self, layer, query, key, value, kv_cache, attention, *rest, **named)

    llm = LLM(load_format="dummy", **engine_options(job))
    with (
        mock.patch.object(Runner, "_prepare_inputs", seen_prepare),
        mock.patch.object(Backend, "do_kv_cache_update", seen_write),
        mock.patch.object(Backend, "forward", seen_attend),
    ):
        played = play(llm, job["cell"], allowed_token_ids=[predict.SAMPLED_TOKEN])
    schedule, accesses = [], []
    for index, step in enumerate(steps):
        found = dict(_native_accesses(step, size))
        for request, new in step["new"].items():
            (_, end, _) = found["read", 0, request]
            schedule.append((index, request, end - new, new))
        accesses.extend(
            (index, layer, action, request, *found[action, layer, request])
            for layer in range(layers)
            for action in ("write", "read")
            for request in step["new"]
        )
    in_order = [(action, layer) for layer in range(layers) for action in ("write", "read")]
    return {
        "steps": played,
        "schedule_sha256": predict.digest(schedule),
        "accesses": len(accesses),
        "access_sha256": predict.digest(accesses),
        "steps_with_other_calls": sum(
            [(action, layer) for action, layer, _ in step["calls"]] != in_order for step in steps
        ),
        "calls": sum(len(step["calls"]) for step in steps),
    }


def _native_accesses(step: dict[str, Any], size: int):
    """Yield ``(action, layer, request), (first token, end token, blocks)`` of one step.

    Everything comes from the arguments of the calls. A write names one slot for each new
    token of the batch, and a read a length and a row of the block table for each request.
    """

    batch, new = step["batch"], step["new"]
    tables: dict[int, dict[str, list[int]]] = {}
    for action, layer, seen in step["calls"]:
        if action == "read":
            lengths, rows = seen
            tables[layer] = {
                name: row[: predict.ceil_div(length, size)]
                for name, length, row in zip(batch, lengths, rows, strict=True)
            }
            for name, length in zip(batch, lengths, strict=True):
                yield (action, layer, name), (0, length, tables[layer][name])
    for action, layer, slots in step["calls"]:
        if action == "write":
            at = 0
            for name in batch:
                mine = slots[at : at + new[name]]
                at += new[name]
                table = tables[layer][name]
                start = table.index(mine[0] // size) * size + mine[0] % size
                end = start + len(mine)
                if mine != [table[t // size] * size + t % size for t in range(start, end)]:
                    raise RuntimeError(f"layer {layer} writes {name} to slots of no interval")
                blocks = table[start // size : predict.ceil_div(end, size)]
                yield (action, layer, name), (start, end, blocks)
            if at != len(slots):
                raise RuntimeError(f"layer {layer} writes {len(slots)} tokens, not {at}")


# SimWorker


def simulated(job: dict[str, Any], out: Path) -> dict[str, Any]:
    log = out / "oracle.jsonl"
    log.unlink(missing_ok=True)  # the observer appends
    os.environ.update(SIMULATED_SETTINGS)
    if job["observer"]:
        os.environ.update(
            {
                "SIMLLM_VLLM_ORACLE_CAPTURE": "1",
                "SIMLLM_VLLM_ORACLE_KV_DETAIL": job["observer"],
                "SIMLLM_VLLM_ORACLE_LOG": str(log),
                "SIMLLM_VLLM_ORACLE_SCOPE": "kv",
            }
        )
    sys.path.insert(0, job["packages"])
    import vllm.platforms

    if job.get("platform") == "cuda":
        from vllm.platforms.cuda import CudaPlatform as Platform
    else:
        from vllm.platforms.cpu import CpuPlatform as Platform
    vllm.platforms._current_platform = Platform()
    from vllm.v1.executor import uniproc_executor

    uniproc_executor.get_ip = lambda: "127.0.0.1"
    uniproc_executor.get_open_port = lambda: 29_500

    import simllm
    from simllm.adapters.vllm import SimExecutorConfig, configure
    from simllm.adapters.vllm.oracle import register_oracle_hooks

    if not Path(simllm.__file__).is_relative_to(job["packages"]):
        raise RuntimeError(f"simllm comes from {simllm.__file__}")
    # the first row of the file names the process
    with mock.patch("os.getpid", return_value=1):
        register_oracle_hooks()

    sink = step_sink(job)
    if "environment" in job:  # the way of `vllm serve`
        os.environ.update(job["environment"])
        configure(step_sink=sink)
    else:
        settings = {"kv_service": job["kv_service"]} if job["kv_service"] else {}
        configure(
            step_sink=sink,
            config=SimExecutorConfig(
                mode="virtual",
                gpu=job["cell"]["gpu"],
                token_id=predict.SAMPLED_TOKEN,
                emit_sampled_request_ids=True,
                step_records_path=str(out / "steps.jsonl"),
                step_results_path=str(out / "results.jsonl"),
                **settings,
            ),
        )
    if job.get("expect_refusal"):
        return _refused(job, sink)
    from vllm import LLM

    llm = LLM(**worker_options(job))
    watch = Watch(job, sink, llm)
    scheduled = record_scheduler() if job.get("record") else None
    with open(out / "reports.txt", "w", encoding="utf-8", newline="\n") as reports:
        watch.reports = None if job["kv_service"] == "per-layer" else reports
        steps = play(llm, job["cell"])
    if scheduled is not None:
        write_recording(job, out, log, scheduled)
    return {"steps": steps, **watch.answer(), **projection_of(job, out, log, watch)}


def worker_options(job: dict[str, Any]) -> dict[str, Any]:
    """Return the options of an engine whose worker, or whose executor, is simulated."""

    if job.get("seam") == "executor":
        from simllm.adapters.vllm import SimExecutor

        return engine_options(job) | {"distributed_executor_backend": SimExecutor}
    return engine_options(job) | {"worker_cls": "simllm.adapters.vllm.SimWorker"}


def step_sink(job: dict[str, Any]) -> Any:
    from simllm.backends.device_step_sink import DeviceRuntimeStepSink
    from simllm.backends.step_lowerer import SerialStepLowererConfig
    from simllm.compute import GPU_ENVELOPES, ModelDims

    cell, model = job["cell"], json.loads((Path(job["model"]) / "config.json").read_text())
    shape = cell["shape"]
    common = {
        "dims": ModelDims(
            num_layers=shape["layers"],
            hidden_size=model["hidden_size"],
            intermediate_size=model["intermediate_size"],
            num_heads=model["num_attention_heads"],
            num_kv_heads=shape["kv_heads"],
            head_size=shape["head_size"],
            vocab_size=model["vocab_size"],
            dtype_bytes=shape["element_bytes"],
        ),
        "gpu": GPU_ENVELOPES[cell["gpu"]],
        "tp_ranks": (0,),
    }
    if job["kv_service"] != "per-layer":
        return DeviceRuntimeStepSink(SerialStepLowererConfig(**common))
    from simllm.core import CoarseDeviceProfile, CoarseDeviceRuntime, KvPoolSpec

    rate = job.get("rate_bps", cell["rate_bps"])
    block_tokens = cell["engine"]["block_tokens"]
    token = 2 * shape["kv_heads"] * shape["head_size"] * shape["element_bytes"]
    pool = KvPoolSpec(
        pool_id=POOL,
        block_bytes=block_tokens * token * shape["layers"],
        block_tokens=block_tokens,
        capacity_blocks=job.get("pool_blocks", cell["engine"]["num_blocks"] - 1),
        num_layers=shape["layers"],
    )
    return DeviceRuntimeStepSink(
        SerialStepLowererConfig(**common, kv_service_rate_bps=rate),
        runtime=CoarseDeviceRuntime(CoarseDeviceProfile(hbm_rate_bps=rate), kv_pools=(pool,)),
    )


def _refused(job: dict[str, Any], sink: Any) -> dict[str, Any]:
    """Build and start an engine that has to refuse, and return how it did."""

    from vllm import LLM

    executed = []
    execute = sink.runtime.execute
    sink.runtime.execute = lambda graph: executed.append(graph) or execute(graph)
    try:
        if job.get("seam") == "worker":
            # more ranks would start more processes, which do not have this sink
            from vllm.engine.arg_utils import EngineArgs

            from simllm.adapters.vllm import SimWorker

            options = worker_options(job)
            configuration = EngineArgs(**options).create_engine_config()
            SimWorker(configuration, 0, 0, "tcp://127.0.0.1:1", is_driver_worker=True)
        else:
            play(LLM(**worker_options(job)), job["cell"])
    except Exception as error:  # noqa: BLE001 - whatever stops the engine is the answer
        return {
            "refused": type(error).__name__,
            "message": str(error),
            "steps_before": len(executed),
        }
    return {"refused": None, "message": "", "steps_before": len(executed)}


class Watch:
    """Look at every graph that the runtime executes, and at the engine's pool beside it."""

    def __init__(self, job: dict[str, Any], sink: Any, llm: Any) -> None:
        self.job = job
        self.sink = sink
        self.runtime = sink.runtime
        self.reports: Any = None
        self.by_layer = job["kv_service"] == "per-layer"
        self.manager = llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_manager
        self.schedule: list[tuple] = []
        self.accesses: list[tuple] = []
        self.lifecycle: list[tuple[str, Any]] = []
        self.steps: list[dict[str, Any]] = []
        self.wrong_operations = 0
        self.blocks_in_another_state = 0
        self.mutations: dict[str, str] | None = None
        self.execute = self.runtime.execute
        self.runtime.execute = self.seen_execute
        self.lower = sink.lowerer.lower
        sink.lowerer.lower = self.seen_lower

    def seen_lower(self, record: Any, observations: Any = None) -> Any:
        for item in record.scheduled:
            computed = item.context_length - item.num_new_tokens
            self.schedule.append(
                (record.step_index, item.request_id, computed, item.num_new_tokens)
            )
        return self.lower(record, observations)

    def seen_execute(self, graph: Any) -> Any:
        if self.by_layer and self.job.get("mutate") and self.mutations is None:
            import mutations

            self.mutations = mutations.refuse_all(graph, self.runtime, self.execute)
        before = self._moved()
        result = self.execute(graph)
        report = self.runtime.last_report
        if self.reports is not None:
            self.reports.write(repr((result, report)) + "\n")
        after = self._moved()
        self.steps.append(
            {
                "attribution": attribution(report),
                "write_bytes": after[0] - before[0],
                "read_bytes": after[1] - before[1],
            }
        )
        if self.by_layer:
            self._look_at(graph, report)
        return result

    def _moved(self) -> tuple[int, int]:
        """Return the bytes that the runtime's ledger has seen written and read."""

        if not self.by_layer:
            return (0, 0)
        pool = self.runtime.kv_ledger.report().pool(POOL)
        return pool.write_bytes, pool.read_bytes

    def _look_at(self, graph: Any, report: Any) -> None:
        from simllm.core import KvCacheWork

        step, shape = graph.step_index, self.job["cell"]["shape"]
        token = 2 * shape["kv_heads"] * shape["head_size"] * shape["element_bytes"]
        served = {
            item.operation_id: item.service_bytes for item in report.visits if item.service_bytes
        }
        for operation in graph.operations:
            work = operation.work
            if not isinstance(work, KvCacheWork):
                continue
            if work.layer is None:
                self.lifecycle.append((operation.operation_id, work))
                continue
            start, end = work.token_start, work.token_end
            blocks = [int(block) for block in work.block_ids]
            self.accesses.append(
                (step, work.layer, work.action.value, work.request_id, start, end, blocks)
            )
            self.wrong_operations += not (
                operation.correlation.layer == work.layer
                and operation.correlation.request_ids == (work.request_id,)
                and work.pool_id == POOL
                and work.dtype == "bfloat16"
                and work.byte_count == (end - start) * token
                and served.get(operation.operation_id) == work.byte_count
            )
        ours = self.sink.kv_blocks()
        theirs = {str(block.block_id): state_of(block) for block in self.manager.block_pool.blocks}
        ledger = self.runtime.kv_ledger
        self.blocks_in_another_state += sum(
            ledger.block_state(POOL, name).value != state for name, state in theirs.items()
        )
        self.steps[-1] |= {
            "ledger_blocks": list(ours),
            "engine_blocks": [
                sum(state == wanted for state in theirs.values())
                for wanted in ("live", "reclaimable")
            ],
        }

    def answer(self) -> dict[str, Any]:
        found: dict[str, Any] = {
            "schedule_sha256": predict.digest(self.schedule),
            "attribution": [step.pop("attribution") for step in self.steps],
        }
        if not self.by_layer:
            return found
        return found | {
            "accesses": len(self.accesses),
            "access_sha256": predict.digest(self.accesses),
            "wrong_operations": self.wrong_operations,
            "blocks_in_another_state": self.blocks_in_another_state,
            "mutations": self.mutations,
            **{name: [step[name] for step in self.steps] for name in self.steps[0]},
        }


def state_of(block: Any) -> str:
    """Return the state of a block of vLLM's pool in the words of the runtime's ledger."""

    if block.is_null:
        return "free"
    if block.ref_cnt:
        return "live"
    return "free" if block.block_hash is None else "reclaimable"


def attribution(report: Any) -> dict[str, int]:
    """Return how the critical path of a step divides its time."""

    found = {
        (segment.operation_id, segment.participant_rank): segment.attribution
        for operation in report.operations
        for segment in operation.critical_segments
    }
    names = ("queue_ps", "kv_ps", "kernel_ps", "dma_ps", "collective_ps", "nic_ps", "control_ps")
    path = [found[key] for key in report.realized_critical_path_segments]
    return {name: sum(getattr(part, name) for part in path) for name in names}


def projection_of(job: dict[str, Any], out: Path, log: Path, watch: Watch) -> dict[str, Any]:
    """Project the finished file of the observer, as anybody can who gets it later."""

    if not job["observer"]:
        return {}
    from simllm.adapters.vllm.kv_bridge import (
        VllmKvGeometry,
        read_vllm_kv_sidecar,
        vllm_kv_projection_to_json,
    )

    engine, shape = job["cell"]["engine"], job["cell"]["shape"]
    projection = read_vllm_kv_sidecar(
        log,
        VllmKvGeometry(
            pool_id=POOL,
            block_tokens=engine["block_tokens"],
            capacity_blocks=engine["num_blocks"],
            num_layers=shape["layers"],
            num_kv_heads=shape["kv_heads"],
            head_size=shape["head_size"],
            dtype="bfloat16",
            dtype_bytes=shape["element_bytes"],
        ),
    )
    (out / "projection.json").write_text(
        json.dumps(vllm_kv_projection_to_json(projection), sort_keys=True), encoding="utf-8"
    )
    if not watch.by_layer:
        return {}
    names = [name for name, _ in projection.operations]
    return {
        "lifecycle": {
            "projected": len(names),
            "executed": len(watch.lifecycle),
            "distinct": len(set(names)),
            "same": watch.lifecycle == list(projection.operations),
        }
    }


# A recording for the tests, which have no vLLM


def record_scheduler() -> list[dict[str, Any]]:
    """Keep what the scheduler tells the model runner from now on."""

    from simllm.adapters.vllm import SimModelRunner

    scheduled: list[dict[str, Any]] = []
    execute_model = SimModelRunner.execute_model

    def seen_execute_model(self, output, *rest):
        cached = output.scheduled_cached_reqs
        scheduled.append(
            {
                "scheduled_new_reqs": [
                    {
                        "req_id": item.req_id,
                        "prompt_token_ids": item.prompt_token_ids,
                        "block_ids": item.block_ids,
                        "num_computed_tokens": item.num_computed_tokens,
                    }
                    for item in output.scheduled_new_reqs
                ],
                "scheduled_cached_reqs": {
                    "req_ids": cached.req_ids,
                    "resumed_req_ids": sorted(cached.resumed_req_ids),
                    "new_block_ids": cached.new_block_ids,
                    "num_computed_tokens": cached.num_computed_tokens,
                    "num_output_tokens": cached.num_output_tokens,
                },
                "num_scheduled_tokens": output.num_scheduled_tokens,
                "finished_req_ids": sorted(output.finished_req_ids),
                "preempted_req_ids": sorted(output.preempted_req_ids or ()),
            }
        )
        # the engine changes these lists later
        scheduled[-1] = json.loads(json.dumps(scheduled[-1]))
        return execute_model(self, output, *rest)

    SimModelRunner.execute_model = seen_execute_model
    return scheduled


def write_recording(
    job: dict[str, Any], out: Path, log: Path, scheduled: list[dict[str, Any]]
) -> None:
    parts = {
        "source": json.dumps(
            "vLLM 0.27.1 with SimWorker, from examples/vllm_layer_kv_service_v1/engine_arm.py"
        ),
        "cell": json.dumps(job["cell"]),
        "predicted": json.dumps(predict.predict(job["cell"])),
        "scheduler_outputs": "[\n" + ",\n".join(map(json.dumps, scheduled)) + "\n]",
        "rows": "[\n" + ",\n".join(log.read_text(encoding="utf-8").splitlines()) + "\n]",
    }
    text = ",\n".join(f'"{name}": {part}' for name, part in parts.items())
    (out / "recording.json").write_text("{\n" + text + "\n}\n", encoding="utf-8", newline="\n")


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(job["out"])
    os.environ.update(SETTINGS)
    os.environ["VLLM_CACHE_ROOT"] = str(out / "cache")
    answer = {"native": native, "simulated": simulated}[job["arm"]](job, out)
    answer["engine"] = engine_identity()
    (out / "answer.json").write_text(
        json.dumps(answer, indent=1, sort_keys=True), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
