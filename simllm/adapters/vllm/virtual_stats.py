"""Request statistics in virtual time, from step records and step results.

vLLM derives its latency statistics from wall-clock timestamps. Under the
virtual clock those say how fast the simulator ran and nothing about the
simulated hardware. This module computes the same statistics from what the
executor recorded, where every time is virtual. It holds the arithmetic, the
two places the steps can be read from, and the switch that offers
:class:`simllm.adapters.vllm.SimStatLogger` to vLLM. It never imports vLLM.

A saved run needs nothing else::

    from simllm.core import step_records_from_jsonl
    from simllm.core.step_io import step_results_from_jsonl

    stats = VirtualRequestStats()
    for record, result in zip(step_records_from_jsonl(records_path),
                              step_results_from_jsonl(results_path)):
        stats.consume(record, result)
    finished = stats.take_interval().finished_requests

A token appears when its step completes. The time to first token runs from the
first schedule of the request, because an executor never learns when a request
arrived. A step sink that was told the arrival times reports request metrics
with its results, and then those are used instead.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import sys
from collections import Counter, deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar, Protocol

from simllm.core import (
    RequestPhase,
    StepRecord,
    StepResult,
    sampled_request_ids,
    step_record_from_json,
    step_result_from_json,
)

VIRTUAL_STATS_ENV = "SIMLLM_VLLM_VIRTUAL_STATS"
STEP_RECORDS_ENV = "SIMLLM_VLLM_STEP_RECORDS"
STEP_RESULTS_ENV = "SIMLLM_VLLM_STEP_RESULTS"
SAMPLED_IDS_ENV = "SIMLLM_VLLM_SAMPLED_REQUEST_IDS"

#: the clock of a time to first token starts when the request is first scheduled
TTFT_FROM_FIRST_SCHEDULE = "first-schedule"
#: it starts at the arrival that the step sink was given
TTFT_FROM_STEP_SINK = "step-sink"


@dataclass(frozen=True)
class FirstToken:
    """The first token of one request."""

    request_id: str
    completed_at_ps: int
    ttft_ps: int
    ttft_origin: str


@dataclass(frozen=True)
class FinishedRequest:
    """The whole life of one request.

    ``tpot_ps`` is the mean time between two tokens, exact, and ``None`` when
    there was only one. A request that ended without a token, for example
    because its client left, has no latency at all. ``prompt_tokens`` counts the
    prompt positions that were computed: positions found in the prefix cache
    are missing, and a prompt that was computed again after a preemption counts
    twice.
    """

    request_id: str
    ttft_ps: int | None
    ttft_origin: str
    tpot_ps: Fraction | None
    end_to_end_ps: int | None
    prompt_tokens: int
    generation_tokens: int


@dataclass
class VirtualInterval:
    """Everything that happened between two reports."""

    started_at_ps: int
    ended_at_ps: int
    steps: int = 0
    prompt_tokens: int = 0
    generation_tokens: int = 0
    first_tokens: list[FirstToken] = field(default_factory=list)
    #: gaps between consecutive tokens, for each request that produced one
    inter_token_latencies_ps: dict[str, list[int]] = field(default_factory=dict)
    finished_requests: list[FinishedRequest] = field(default_factory=list)


@dataclass
class _OpenRequest:
    started_at_ps: int
    ttft_origin: str = TTFT_FROM_FIRST_SCHEDULE
    first_token_at_ps: int | None = None
    last_token_at_ps: int | None = None
    last_token_step: int | None = None
    prompt_tokens: int = 0
    generation_tokens: int = 0


class VirtualRequestStats:
    """Follow requests through the recorded steps, one step at a time."""

    def __init__(self) -> None:
        self._open: dict[str, _OpenRequest] = {}
        self._interval: VirtualInterval | None = None
        self._last_step_index: int | None = None

    def consume(self, record: StepRecord, result: StepResult) -> None:
        """Account for one step."""

        if result.step_index != record.step_index:
            raise ValueError(
                f"the result of step {result.step_index} does not belong to the "
                f"record of step {record.step_index}"
            )
        if self._last_step_index is not None and record.step_index <= self._last_step_index:
            raise ValueError(
                f"step {record.step_index} follows step {self._last_step_index}"
            )
        self._last_step_index = record.step_index
        interval = self._interval
        if interval is None:
            interval = self._interval = VirtualInterval(
                record.virtual_time_ps, record.virtual_time_ps
            )
        interval.steps += 1
        interval.ended_at_ps = max(interval.ended_at_ps, result.completed_at_ps)

        # A completion is reported with the next step, so it comes first: a
        # request of the same name in this step would be a new one.
        for request_id in record.finished_request_ids:
            self.finish(request_id)

        for scheduled in record.scheduled:
            request = self._open.setdefault(
                scheduled.request_id, _OpenRequest(record.virtual_time_ps)
            )
            if scheduled.phase is RequestPhase.PREFILL:
                request.prompt_tokens += scheduled.num_new_tokens
                interval.prompt_tokens += scheduled.num_new_tokens

        try:
            sampled = sampled_request_ids(record)
        except ValueError as exc:
            raise ValueError(
                f"step {record.step_index}: {exc}; {SAMPLED_IDS_ENV}=1 adds the identities"
            ) from exc
        metrics = {metric.request_id: metric for metric in result.request_metrics}
        for scheduled in record.scheduled:
            if scheduled.request_id not in sampled:
                continue
            request = self._open[scheduled.request_id]
            metric = metrics.get(scheduled.request_id)
            token_at_ps = result.completed_at_ps if metric is None else metric.completed_at_ps
            if request.first_token_at_ps is None:
                if metric is not None:
                    request.started_at_ps = token_at_ps - metric.ttft_ps
                    request.ttft_origin = TTFT_FROM_STEP_SINK
                request.first_token_at_ps = token_at_ps
                interval.first_tokens.append(
                    FirstToken(
                        request_id=scheduled.request_id,
                        completed_at_ps=token_at_ps,
                        ttft_ps=token_at_ps - request.started_at_ps,
                        ttft_origin=request.ttft_origin,
                    )
                )
            else:
                interval.inter_token_latencies_ps.setdefault(
                    scheduled.request_id, []
                ).append(token_at_ps - request.last_token_at_ps)
            request.last_token_at_ps = token_at_ps
            request.last_token_step = record.step_index
            request.generation_tokens += 1
            interval.generation_tokens += 1

    def finish(self, request_id: str) -> None:
        """Close a request. A request that is not open is ignored."""

        request = self._open.pop(request_id, None)
        if request is None:
            return
        assert self._interval is not None  # an open request was consumed
        first, last = request.first_token_at_ps, request.last_token_at_ps
        gaps = request.generation_tokens - 1
        self._interval.finished_requests.append(
            FinishedRequest(
                request_id=request_id,
                ttft_ps=None if first is None else first - request.started_at_ps,
                ttft_origin=request.ttft_origin,
                tpot_ps=Fraction(last - first, gaps) if gaps > 0 else None,
                end_to_end_ps=None if last is None else last - request.started_at_ps,
                prompt_tokens=request.prompt_tokens,
                generation_tokens=request.generation_tokens,
            )
        )

    def finish_reported(self, reported: Iterable[tuple[str, int]]) -> None:
        """Close the requests that a front end saw finishing.

        Each entry is the client's name of a request and the number of tokens it
        got. The records name a finished request one step later, and an engine in
        the same process stops before that last, empty step, so a report closes
        a request where it is certain: the name and the number of tokens agree,
        the last token came with the newest step, and there are as many such
        requests as reports. Otherwise the record decides. An engine in another
        process may be some steps ahead, and a client may use a name again.
        """

        for (external_id, tokens), count in Counter(reported).items():
            names = matching_request_ids(
                external_id,
                [
                    request_id
                    for request_id, request in self._open.items()
                    if request.generation_tokens == tokens
                    and request.last_token_step == self._last_step_index
                ],
            )
            if len(names) == count:
                for request_id in names:
                    self.finish(request_id)

    def take_interval(self) -> VirtualInterval:
        """Everything since the previous call, and start a new interval."""

        interval = self._interval or VirtualInterval(0, 0)
        if self._interval is not None:
            self._interval = VirtualInterval(interval.ended_at_ps, interval.ended_at_ps)
        return interval


class StepSource(Protocol):
    """Where a stat logger reads completed steps from."""

    def poll(self) -> Sequence[tuple[StepRecord, StepResult]]:
        """The steps completed since the last call, in order."""
        ...


class ExecutorStepSource:
    """The steps of a :class:`~simllm.adapters.vllm.SimExecutor` in this process."""

    def __init__(self, executor: Any) -> None:
        self._executor = executor
        self._taken = 0

    def poll(self) -> list[tuple[StepRecord, StepResult]]:
        records, results = self._executor.step_records, self._executor.step_results
        # a producer may append the record of a step before its result
        ready = min(len(records), len(results))
        steps = list(
            zip(records[self._taken : ready], results[self._taken : ready], strict=True)
        )
        self._taken = ready
        return steps


class StreamStepSource:
    """The steps of an executor in another process, read from its two files.

    The executor empties the results file when it is built and appends every
    result after its record. Results are therefore read first, and each one
    finds its record. The records file alone would not do: until the first step
    it may still hold an earlier run.
    """

    def __init__(self, records_path: str | Path, results_path: str | Path) -> None:
        self._records = _JsonlTail(records_path)
        self._results = _JsonlTail(results_path)
        self._unmatched: deque[StepRecord] = deque()

    def poll(self) -> list[tuple[StepRecord, StepResult]]:
        results = [step_result_from_json(row) for row in self._results.read()]
        if not results:
            return []
        self._unmatched.extend(step_record_from_json(row) for row in self._records.read())
        if len(self._unmatched) < len(results):
            raise RuntimeError(
                f"{self._results.path} holds results whose records are missing from "
                f"{self._records.path}"
            )
        return [(self._unmatched.popleft(), result) for result in results]


class _JsonlTail:
    """The complete lines a growing file gained since the last look."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._offset = 0

    def read(self) -> list[dict[str, Any]]:
        try:
            with open(self.path, "rb") as handle:
                if handle.seek(0, os.SEEK_END) < self._offset:
                    raise RuntimeError(
                        f"{self.path} was emptied while it was read; does a second "
                        "engine write to it?"
                    )
                handle.seek(self._offset)
                data = handle.read()
        except FileNotFoundError:
            return []
        complete = data[: data.rfind(b"\n") + 1]
        self._offset += len(complete)
        return [json.loads(line) for line in complete.splitlines() if line.strip()]


def matching_request_ids(external_id: str, internal_ids: Sequence[str]) -> list[str]:
    """The engine's names for a request that a client called ``external_id``.

    vLLM appends a dash and eight random hexadecimal digits to the client's
    name, and puts ``<index>_`` in front of it when one request asks for several
    answers.
    """

    pattern = re.compile(rf"(\d+_)?{re.escape(external_id)}(-[0-9a-f]{{8}})?")
    return [name for name in internal_ids if pattern.fullmatch(name)]


# The plugin. vLLM's asynchronous engine turns its statistics on as soon as it
# finds one stat-logger plugin, even under --disable-log-stats. An entry point in
# the package metadata would therefore change every deployment that merely has
# SimLLM installed. This one exists only in processes that asked for it.

STAT_LOGGER_GROUP = "vllm.stat_logger_plugins"
#: also the name of the general plugin, so one VLLM_PLUGINS entry allows both
PLUGIN_NAME = "simllm_virtual_stats"


class _StatLoggerPackage(importlib.metadata.Distribution):
    """A package that holds nothing but the entry point of the stat logger."""

    _FILES: ClassVar[dict[str, str]] = {
        "METADATA": f"Metadata-Version: 2.1\nName: {PLUGIN_NAME}\nVersion: 1\n",
        "entry_points.txt": (
            f"[{STAT_LOGGER_GROUP}]\n"
            f"{PLUGIN_NAME} = simllm.adapters.vllm.stat_logger:SimStatLogger\n"
        ),
    }

    def read_text(self, filename: str) -> str | None:
        return self._FILES.get(filename)

    def locate_file(self, path: Any) -> Path:
        raise FileNotFoundError(f"{PLUGIN_NAME} has no files, asked for {path}")


class _StatLoggerFinder(importlib.metadata.DistributionFinder):
    """Offers :class:`_StatLoggerPackage` to ``importlib.metadata``."""

    package_name = PLUGIN_NAME

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        return None  # there is no module to import

    def find_distributions(
        self,
        context: importlib.metadata.DistributionFinder.Context = (
            importlib.metadata.DistributionFinder.Context()  # noqa: B008
        ),
    ) -> Iterator[importlib.metadata.Distribution]:
        if os.environ.get(VIRTUAL_STATS_ENV) and context.name in (None, PLUGIN_NAME):
            yield _StatLoggerPackage()


def register_virtual_stats() -> None:
    """vLLM general-plugin entry point, inert unless explicitly enabled."""

    if not os.environ.get(VIRTUAL_STATS_ENV):
        return
    if any(getattr(finder, "package_name", None) == PLUGIN_NAME for finder in sys.meta_path):
        return
    sys.meta_path.append(_StatLoggerFinder())
