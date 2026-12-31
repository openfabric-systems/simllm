"""The engine loop of vLLM 0.27.1 around one executor, without vLLM.

An executor sees an engine through the calls it receives and the schedules in
them. :class:`StandinEngine` makes the same calls in the same order, with the
same schedules, as the pinned engine does for text requests that end at their
token limit. It keeps the names of the pinned engine core (``scheduler``,
``model_executor``, ``batch_queue``, ``step_fn``), so one observer can watch
either.

Prefix caching, preemption, speculative decoding, structured output and
asynchronous scheduling are not transcribed.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from simllm.adapters.vllm_standin.config import VllmConfig
from simllm.adapters.vllm_standin.transcribed import (
    Executor,
    FinishedRequestStats,
    IterationStats,
    ModelRunnerOutput,
    NewRequestData,
    SchedulerOutput,
    SchedulerStats,
    StatLoggerBase,
)

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class _Request:
    request_id: str
    external_id: str
    prompt_token_ids: list[int]
    max_tokens: int
    output_token_ids: list[int] = field(default_factory=list)
    block_ids: list[int] = field(default_factory=list)
    num_computed_tokens: int = 0

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)


@dataclass(frozen=True)
class RequestOutput:
    """The new tokens of one request, under the client's name for it."""

    request_id: str
    new_token_ids: list[int]
    finished: bool


@dataclass(frozen=True)
class StepOutputs:
    """What one step gives back to the front end."""

    outputs: list[RequestOutput]
    scheduler_stats: SchedulerStats
    iteration_stats: IterationStats


class StandinScheduler:
    """First come, first served, with chunked prefill.

    Running requests come first, then waiting ones, until the token budget of
    the step is spent. The computed tokens of a request advance when it is
    scheduled and not when the step completes. With several pipeline stages, a
    request whose known tokens are all in flight therefore sits out a step, and
    the scheduler can return an empty batch.
    """

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self.max_model_len = vllm_config.model_config.max_model_len
        self.block_size = vllm_config.cache_config.block_size
        self.use_pp = vllm_config.parallel_config.pipeline_parallel_size > 1
        self.use_v2_model_runner = vllm_config.use_v2_model_runner
        self.requests: dict[str, _Request] = {}
        self.waiting: deque[_Request] = deque()
        self.running: list[_Request] = []
        self.finished_req_ids: set[str] = set()
        self.prev_step_scheduled_req_ids: set[str] = set()
        # vLLM keeps block 0 as its null block
        self.free_block_ids = deque(range(1, vllm_config.cache_config.num_gpu_blocks))
        self.num_usable_blocks = len(self.free_block_ids)

    def add_request(self, request: _Request) -> None:
        self.requests[request.request_id] = request
        self.waiting.append(request)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def has_requests(self) -> bool:
        """Also true while finished requests wait to be reported to the workers."""

        return self.has_unfinished_requests() or bool(self.finished_req_ids)

    def schedule(self) -> SchedulerOutput:
        output = SchedulerOutput.make_empty()
        budget = self.max_num_batched_tokens
        for request in self.running:
            tokens = min(request.num_tokens - request.num_computed_tokens, budget)
            if tokens:
                self._schedule_running(output, request, tokens)
                budget -= tokens
        while self.waiting and budget and len(self.running) < self.max_num_seqs:
            request = self.waiting.popleft()
            tokens = min(request.num_tokens, budget)
            self._schedule_new(output, request, tokens)
            self.running.append(request)
            budget -= tokens

        output.total_num_scheduled_tokens = sum(output.num_scheduled_tokens.values())
        output.finished_req_ids, self.finished_req_ids = self.finished_req_ids, set()
        output.preempted_req_ids = set()
        self.prev_step_scheduled_req_ids = set(output.num_scheduled_tokens)
        for request_id, tokens in output.num_scheduled_tokens.items():
            self.requests[request_id].num_computed_tokens += tokens
        return output

    def _schedule_running(
        self, output: SchedulerOutput, request: _Request, tokens: int
    ) -> None:
        request_id, start = request.request_id, request.num_computed_tokens
        block_ids = self._allocate(request, tokens)
        output.num_scheduled_tokens[request_id] = tokens
        cached = output.scheduled_cached_reqs
        cached.req_ids.append(request_id)
        if self.use_pp:
            # the last stage samples and the first one needs the token
            cached.new_token_ids.append(request.all_token_ids[start : start + tokens])
        if (
            not self.use_v2_model_runner
            and request_id not in self.prev_step_scheduled_req_ids
        ):
            cached.all_token_ids[request_id] = request.all_token_ids
        cached.new_block_ids.append((block_ids,) if block_ids else None)
        cached.num_computed_tokens.append(start)
        cached.num_output_tokens.append(len(request.output_token_ids))

    def _schedule_new(self, output: SchedulerOutput, request: _Request, tokens: int) -> None:
        output.num_scheduled_tokens[request.request_id] = tokens
        output.scheduled_new_reqs.append(
            NewRequestData(
                req_id=request.request_id,
                prompt_token_ids=request.prompt_token_ids,
                mm_features=[],
                sampling_params=None,
                pooling_params=None,
                block_ids=(self._allocate(request, tokens),),
                num_computed_tokens=request.num_computed_tokens,
                lora_request=None,
                prefill_token_ids=(
                    request.all_token_ids if self.use_v2_model_runner else None
                ),
            )
        )

    def _allocate(self, request: _Request, tokens: int) -> list[int]:
        """The additional blocks that ``tokens`` more positions need."""

        positions = request.num_computed_tokens + tokens
        missing = -(-positions // self.block_size) - len(request.block_ids)
        if missing > len(self.free_block_ids):
            raise NotImplementedError(
                f"the pool of {self.num_usable_blocks} blocks is full, and the stand-in "
                "scheduler has no preemption: give it more blocks"
            )
        block_ids = [self.free_block_ids.popleft() for _ in range(missing)]
        request.block_ids += block_ids
        return block_ids

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> StepOutputs:
        outputs: list[RequestOutput] = []
        front_end = IterationStats()
        for request_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[request_id]
            index = model_runner_output.req_id_to_index[request_id]
            token_ids = model_runner_output.sampled_token_ids[index]
            if not token_ids:
                continue  # the prompt is not complete yet
            if not request.output_token_ids:
                front_end.prompt_token_stats.computed += len(request.prompt_token_ids)
                front_end.prompt_token_stats.total += len(request.prompt_token_ids)
            request.output_token_ids += token_ids
            front_end.num_generation_tokens += len(token_ids)
            finished = (
                len(request.output_token_ids) >= request.max_tokens
                or request.num_tokens >= self.max_model_len
            )
            if finished:
                self._finish(request)
                front_end.finished_requests.append(
                    FinishedRequestStats(
                        finish_reason="length",
                        request_id=request.external_id,
                        num_prompt_tokens=len(request.prompt_token_ids),
                        num_generation_tokens=len(request.output_token_ids),
                        max_tokens_param=request.max_tokens,
                    )
                )
            outputs.append(RequestOutput(request.external_id, list(token_ids), finished))
        return StepOutputs(outputs, self.make_stats(), front_end)

    def _finish(self, request: _Request) -> None:
        self.running.remove(request)
        del self.requests[request.request_id]
        self.finished_req_ids.add(request.request_id)
        self.free_block_ids.extend(reversed(request.block_ids))

    def make_stats(self) -> SchedulerStats:
        return SchedulerStats(
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.waiting),
            kv_cache_usage=1.0 - len(self.free_block_ids) / self.num_usable_blocks,
        )


class StandinEngine:
    """One engine: executor, scheduler, step loop and front end.

    ``executor_class`` is what ``--distributed-executor-backend`` names. Each
    entry of ``stat_loggers`` is called with the configuration and the engine
    index, like the ``stat_loggers`` of vLLM's ``LLMEngine``.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: Callable[[VllmConfig], Executor],
        *,
        stat_loggers: Sequence[Callable[[VllmConfig, int], StatLoggerBase]] = (),
    ) -> None:
        self.vllm_config = vllm_config
        self.model_executor = executor_class(vllm_config)
        self._initialize_kv_caches()
        self.scheduler = StandinScheduler(vllm_config)
        self.batch_queue_size = vllm_config.max_concurrent_batches
        #: steps in flight, the newest on the left; ``None`` with one stage
        self.batch_queue: deque[tuple[Any, SchedulerOutput, Any]] | None = None
        #: one iteration of the engine core: its outputs, and whether a batch ran
        self.step_fn: Callable[[], tuple[StepOutputs | None, bool]] = self._step
        if self.batch_queue_size > 1:
            self.batch_queue = deque(maxlen=self.batch_queue_size)
            self.step_fn = self._step_with_batch_queue
        self.stat_loggers = [factory(vllm_config, 0) for factory in stat_loggers]
        for stat_logger in self.stat_loggers:
            stat_logger.log_engine_initialized()
        self.model_executor.reset_mm_cache()
        self._num_requests = 0

    def _initialize_kv_caches(self) -> None:
        cache_config = self.vllm_config.cache_config
        specs_by_worker = self.model_executor.get_kv_cache_specs()
        memory_by_worker = self.model_executor.determine_available_memory()
        num_blocks = cache_config.num_gpu_blocks_override
        if num_blocks is None:
            num_blocks = min(
                memory // sum(spec.page_size_bytes for spec in specs.values())
                for specs, memory in zip(specs_by_worker, memory_by_worker, strict=True)
            )
        cache_config.num_gpu_blocks = num_blocks
        # vLLM passes the tensor layout of every worker, and the adapter ignores it
        self.model_executor.initialize_from_config([None] * len(specs_by_worker))
        self.model_executor.compile_or_warm_up_model()
        compilation_config = self.vllm_config.compilation_config
        logger.info(
            "stand-in engine: %d KV blocks, %.2f s of compilation",
            num_blocks,
            compilation_config.compilation_time + compilation_config.encoder_compilation_time,
        )

    def add_request(
        self, request_id: str, prompt_token_ids: Iterable[int], max_tokens: int
    ) -> str:
        """Queue a request and return the name the engine uses for it."""

        prompt = list(prompt_token_ids)
        max_model_len = self.vllm_config.model_config.max_model_len
        if not 0 < len(prompt) < max_model_len:
            raise ValueError(
                f"a prompt must have 1 to {max_model_len - 1} tokens, got {len(prompt)}"
            )
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be at least 1, got {max_tokens}")
        # vLLM appends eight random hexadecimal digits; a counter repeats itself
        internal_id = f"{request_id}-{self._num_requests:08x}"
        self._num_requests += 1
        self.scheduler.add_request(_Request(internal_id, request_id, prompt, max_tokens))
        return internal_id

    # The engine core

    def _step(self) -> tuple[StepOutputs | None, bool]:
        """``EngineCore.step``: schedule, execute and update, one batch at a time."""

        if not self.scheduler.has_requests():
            return None, False
        scheduler_output = self.scheduler.schedule()
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        model_output = future.result()
        if model_output is None:
            model_output = self.model_executor.sample_tokens(None)
        outputs = self.scheduler.update_from_output(scheduler_output, model_output)
        return outputs, scheduler_output.total_num_scheduled_tokens > 0

    def _step_with_batch_queue(self) -> tuple[StepOutputs | None, bool]:
        """``EngineCore.step_with_batch_queue``: one batch in every stage.

        Filling the queue comes before waiting for a result.
        """

        queue = self.batch_queue
        assert queue is not None and len(queue) < self.batch_queue_size
        model_executed = False
        if self.scheduler.has_requests():
            scheduler_output = self.scheduler.schedule()
            execute_future = self.model_executor.execute_model(
                scheduler_output, non_block=True
            )
            model_executed = scheduler_output.total_num_scheduled_tokens > 0
            future = (
                self.model_executor.sample_tokens(None, non_block=True)
                if model_executed
                else execute_future
            )
            queue.appendleft((future, scheduler_output, execute_future))
            if len(queue) < self.batch_queue_size and (
                model_executed or self.scheduler.has_requests()
            ):
                return None, model_executed
        elif not queue:
            return None, False

        future, scheduler_output, execute_future = queue.pop()
        model_output = future.result()
        if model_output is None:
            execute_future.result()  # raises the error of the failed step
            raise RuntimeError("the step returned no output")
        return self.scheduler.update_from_output(scheduler_output, model_output), model_executed

    # The front end

    def step(self) -> list[RequestOutput]:
        """``LLMEngine.step``: one iteration of the core and its outputs.

        Stat loggers hear only of iterations that produced an output.
        """

        step, _ = self.step_fn()
        if step is None:
            return []
        if step.outputs:
            self._record_stats(step.scheduler_stats, step.iteration_stats)
        return step.outputs

    def run(self) -> None:
        """Step until every request has its last token, as ``LLM.generate`` does.

        The step that would tell the executor about the last finished requests
        never runs.
        """

        while self.scheduler.has_unfinished_requests():
            self.step()

    def run_busy_loop(self) -> None:
        """Step until nothing is left, as the engine process of ``AsyncLLM`` does.

        Stat loggers hear of every step, and get no front-end statistics for a
        step without outputs.
        """

        while self.scheduler.has_requests() or self.batch_queue:
            step, _ = self.step_fn()
            if step is not None:
                self._record_stats(
                    step.scheduler_stats, step.iteration_stats if step.outputs else None
                )

    def _record_stats(
        self, scheduler_stats: SchedulerStats, iteration_stats: IterationStats | None
    ) -> None:
        for stat_logger in self.stat_loggers:
            stat_logger.record(
                scheduler_stats=scheduler_stats,
                iteration_stats=iteration_stats,
                mm_cache_stats=None,
                engine_idx=0,
            )
