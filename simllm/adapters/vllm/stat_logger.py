"""vLLM stat logger that reports a simulated run in virtual time.

vLLM calls a stat logger after the outputs of an engine step reached the front
end. Each call here appends one JSON line with what happened since the previous
one: the steps, the tokens, every first token, every gap between tokens and
every finished request, all in virtual picoseconds. See
:mod:`simllm.adapters.vllm.virtual_stats` for how the latencies are defined.

``vllm serve`` runs the engine in another process, so the steps come from the
two files the executor writes there::

    SIMLLM_VLLM_VIRTUAL_STATS=stats.jsonl \\
    SIMLLM_VLLM_STEP_RECORDS=records.jsonl \\
    SIMLLM_VLLM_STEP_RESULTS=results.jsonl \\
    vllm serve <model> \\
        --distributed-executor-backend simllm.adapters.vllm.SimExecutor

An engine in the same process is read directly::

    LLMEngine.from_engine_args(
        args, stat_loggers=[partial(SimStatLogger, path="stats.jsonl")]
    )
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from simllm.adapters.vllm.executor import _parallel_size, latest_executor
from simllm.adapters.vllm.virtual_stats import (
    SAMPLED_IDS_ENV,
    STEP_RECORDS_ENV,
    STEP_RESULTS_ENV,
    VIRTUAL_STATS_ENV,
    ExecutorStepSource,
    StepSource,
    StreamStepSource,
    VirtualInterval,
    VirtualRequestStats,
)
from simllm.compute import PS_PER_SECOND

try:
    from vllm.v1.metrics.loggers import StatLoggerBase as _StatLoggerBase
except ImportError:
    _StatLoggerBase = object

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = logging.getLogger(__name__)

VIRTUAL_STATS_SCHEMA = "simllm-vllm-virtual-stats-v1"


class SimStatLogger(_StatLoggerBase):
    """Append request statistics in virtual time to a JSONL file.

    ``path`` defaults to ``SIMLLM_VLLM_VIRTUAL_STATS``. ``source`` defaults to
    the executor of ``vllm_config`` when it runs in this process, and otherwise
    to the two step files.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_index: int = 0,
        *,
        path: str | Path | None = None,
        source: StepSource | None = None,
    ) -> None:
        path = path or os.environ.get(VIRTUAL_STATS_ENV)
        if not path:
            raise ValueError(f"SimStatLogger needs an output file: set {VIRTUAL_STATS_ENV}")
        self.engine_index = engine_index
        self.path = Path(path)
        self._source = source if source is not None else _default_source(vllm_config)
        self._stats = VirtualRequestStats()
        self._sequence = 0
        #: virtual time, prompt tokens and generated tokens since the last log line
        self._since_log = [0, 0, 0]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def record(
        self,
        scheduler_stats: Any,
        iteration_stats: Any,
        mm_cache_stats: Any = None,
        engine_idx: int = 0,
    ) -> None:
        """Account for the steps since the last call; write a row if there is news."""

        for record, result in self._source.poll():
            self._stats.consume(record, result)
        frontend_tokens = (0, 0)
        if iteration_stats is not None:
            frontend_tokens = (
                iteration_stats.num_prompt_tokens,
                iteration_stats.num_generation_tokens,
            )
            self._stats.finish_reported(
                (finished.request_id, finished.num_generation_tokens)
                for finished in iteration_stats.finished_requests
                if finished.request_id is not None
            )
        interval = self._stats.take_interval()
        if interval.steps or interval.finished_requests or any(frontend_tokens):
            self._write_row(interval, frontend_tokens, scheduler_stats)

    def log_engine_initialized(self) -> None:
        logger.info(
            "Engine %03d: request statistics in virtual time go to %s",
            self.engine_index,
            self.path,
        )

    def log(self) -> None:
        """Report the throughput in virtual time since the previous log line."""

        elapsed_ps, prompt_tokens, generation_tokens = self._since_log
        if not elapsed_ps:
            return
        self._since_log = [0, 0, 0]
        logger.info(
            "Engine %03d: %.6f s of virtual time, prompt throughput %.1f tokens/s, "
            "generation throughput %.1f tokens/s",
            self.engine_index,
            elapsed_ps / PS_PER_SECOND,
            prompt_tokens * PS_PER_SECOND / elapsed_ps,
            generation_tokens * PS_PER_SECOND / elapsed_ps,
        )

    def _write_row(
        self,
        interval: VirtualInterval,
        frontend_tokens: tuple[int, int],
        scheduler_stats: Any,
    ) -> None:
        finished = [asdict(request) for request in interval.finished_requests]
        for request in finished:
            if request["tpot_ps"] is not None:
                request["tpot_ps"] = str(request["tpot_ps"])
        row = {
            "schema": VIRTUAL_STATS_SCHEMA,
            "engine_index": self.engine_index,
            "sequence": self._sequence,
            "started_at_ps": interval.started_at_ps,
            "ended_at_ps": interval.ended_at_ps,
            "steps": interval.steps,
            "prompt_tokens": interval.prompt_tokens,
            "generation_tokens": interval.generation_tokens,
            "frontend_prompt_tokens": frontend_tokens[0],
            "frontend_generation_tokens": frontend_tokens[1],
            "running_requests": getattr(scheduler_stats, "num_running_reqs", None),
            "waiting_requests": getattr(scheduler_stats, "num_waiting_reqs", None),
            "kv_cache_usage": getattr(scheduler_stats, "kv_cache_usage", None),
            "first_tokens": [asdict(token) for token in interval.first_tokens],
            "inter_token_latencies_ps": interval.inter_token_latencies_ps,
            "finished_requests": finished,
        }
        with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row) + "\n")
        self._sequence += 1
        self._since_log[0] += interval.ended_at_ps - interval.started_at_ps
        self._since_log[1] += interval.prompt_tokens
        self._since_log[2] += interval.generation_tokens


def _default_source(vllm_config: Any) -> StepSource:
    executor = latest_executor()
    if executor is not None and executor.vllm_config is vllm_config:
        if not executor.config.emit_sampled_request_ids:
            raise ValueError(
                "SimStatLogger needs to know which requests sampled a token: set "
                f"{SAMPLED_IDS_ENV}=1 or SimExecutorConfig(emit_sampled_request_ids=True)"
            )
        return ExecutorStepSource(executor)

    paths = {name: os.environ.get(name) for name in (STEP_RECORDS_ENV, STEP_RESULTS_ENV)}
    missing = [name for name, path in paths.items() if not path]
    if missing:
        raise ValueError(
            "SimStatLogger found no SimExecutor in this process, and the files of an "
            f"executor in another one need {' and '.join(missing)}"
        )
    parallel_config = vllm_config.parallel_config
    replicas = _parallel_size(parallel_config, "data_parallel_size")
    if replicas > 1:
        raise ValueError(
            f"{replicas} data-parallel replicas would write to the same "
            f"{STEP_RECORDS_ENV} file, so their steps cannot be told apart"
        )
    front_ends = _parallel_size(parallel_config, "_api_process_count")
    if front_ends > 1:
        raise ValueError(
            f"{front_ends} API server processes would each write to the same "
            f"{VIRTUAL_STATS_ENV} file; start one"
        )
    return StreamStepSource(paths[STEP_RECORDS_ENV], paths[STEP_RESULTS_ENV])
