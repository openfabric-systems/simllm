"""Native scheduling and output processing around one core-owned due event.

Scheduling reserves native work now. Its deterministic output stays private
until the core completion authority drives the unchanged frontend step.
When ``IndependentCompositionPolicy`` is explicitly opted in (CORE-70), shared
collective fabric, peer-packet, registration, request-metric reducer,
multi-sequence, paced, replay, native request/parallel extensions, and native
producer-buffer retention compose through the same sole due authority.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from simllm.adapters.vllm._version import PINNED_VLLM_VERSION
from simllm.backends.step_sink import (
    DeferredStepPrice,
    DynamicDeferredStep,
    HtsimStepSink,
)
from simllm.core.engine_steps import (
    CancellationResolution,
    DynamicEngineStepReceipt,
    EngineCancellationAuthority,
    EngineFailureRecoveryRecord,
    EngineStepReceipt,
    EngineStepRuntime,
    IndependentCompositionPolicy,
    PublicationBinding,
    ResetResolution,
)
from simllm.core.step import StepResult
from simllm.core.value_snapshot import value_snapshot

if TYPE_CHECKING:
    from simllm.adapters.vllm.pd_connector import SimPdProducerRetentionHandle


def native_value_snapshot(value: object) -> tuple:
    """Project every field of native message structs, with no opaque fallback."""
    import msgspec

    def project(item: object) -> object:
        if isinstance(item, msgspec.Struct):
            return {name: getattr(item, name) for name in type(item).__struct_fields__}
        return NotImplemented

    return value_snapshot(value, project=project)


def _bindings(owner: object, names: tuple[str, ...]) -> tuple:
    rows = []
    for name in names:
        method = getattr(owner, name)
        function = getattr(method, "__func__", method)
        rows.append(
            (
                name,
                id(getattr(method, "__self__", None)),
                id(function),
                id(getattr(function, "__code__", None)),
            )
        )
    return tuple(rows)


@dataclass(frozen=True)
class PreparedExecutorStep:
    """An unpublished executor projection bound privately by the core runtime."""

    executor: Any
    scheduler_output: Any
    translated: Any
    price: DeferredStepPrice | DynamicDeferredStep
    model_output: Any
    released_sending_ids: tuple[str, ...] = ()
    producer_retention: SimPdProducerRetentionHandle | None = None


def _executor_values(prepared: PreparedExecutorStep) -> tuple:
    executor = prepared.executor
    local = executor._runtime
    base = (
        id(executor),
        id(local),
        id(executor.step_sink),
        id(local.step_sink),
        id(executor.clock),
        id(local.clock),
        id(executor.config),
        id(local.config),
        id(executor.compute_provider),
        type(executor.compute_provider).__module__,
        type(executor.compute_provider).__qualname__,
        vars(executor.compute_provider),
        executor.config,
        local.config,
        executor.dims,
        executor.gpu,
        executor.host_model,
        local.gpu,
        local.host_model,
        executor.token_id,
        executor.world_size,
        id(executor.step_records),
        id(local.step_records),
        id(executor.step_results),
        id(local.step_results),
        executor.step_records,
        executor.step_results,
        local.step_index,
        vars(local.translator),
        prepared.translated,
        id(prepared.price),
        native_value_snapshot(prepared.scheduler_output),
        native_value_snapshot(prepared.model_output),
        native_value_snapshot(executor._pending_output),
        _bindings(
            executor,
            (
                "prepare_independent",
                "_sample_output_fields",
                "_empty_output",
                "_run_step",
            ),
        ),
        _bindings(local, ("translate", "settle", "drain")),
    )
    if executor.replay is None and prepared.producer_retention is None:
        return base
    return (
        *base,
        None if executor.replay is None else executor.replay.snapshot(),
        id(prepared.producer_retention),
        prepared.released_sending_ids,
    )


def _needs_dynamic_sink(
    sink: HtsimStepSink,
    *,
    shared_fabric: Any = None,
    shared_peer: Any = None,
    shared_registration: Any = None,
) -> bool:
    if (
        shared_fabric is not None
        or shared_peer is not None
        or shared_registration is not None
    ):
        return True
    cfg = sink.config
    return bool(
        cfg.profile != "rnic-nn-fluid"
        or cfg.placement_manifest is None
        or sink._rank_mapper is None
        or len(set(sink._rank_mapper._host_by_rank.values())) != 1
        or cfg.peer_packet is not None
        or sink._peer_runtime is not None
        or sink._request_metric_reducer is not None
        or cfg.resolved_collective_registration is not None
        or cfg.emit_packet_breakdown
        or cfg.collective_fixed_cost_envelope != "intra-node-fixed-cost-v1"
        or cfg.collective_fixed_cost_arm not in ("lower", "upper")
    )


def validate_executor(
    executor: Any,
    *,
    composition: IndependentCompositionPolicy | None = None,
    shared_fabric: Any = None,
    shared_peer: Any = None,
    shared_registration: Any = None,
) -> None:
    """Reject unsupported service paths before the native scheduler is called."""
    from simllm.adapters.vllm.executor import SimExecutor

    if type(executor) is not SimExecutor:
        raise TypeError("independent completion requires the simulated native executor")
    if composition is None:
        if executor.config.mode != "virtual" or executor.replay is not None:
            raise NotImplementedError(
                "independent completion excludes paced or replay service (CORE-70)"
            )
    else:
        if not isinstance(composition, IndependentCompositionPolicy):
            raise TypeError(
                "composition must be IndependentCompositionPolicy or None"
            )
        if executor.config.mode == "paced" and not composition.allow_paced:
            raise NotImplementedError(
                "independent paced completion requires allow_paced=True (CORE-70)"
            )
        if executor.config.mode not in ("virtual", "paced"):
            raise ValueError(f"unsupported executor mode {executor.config.mode!r}")
        if executor.replay is not None and not composition.allow_replay:
            raise NotImplementedError(
                "independent replay completion requires allow_replay=True (CORE-70)"
            )
    local = executor._runtime
    if (
        not local.is_authority
        or executor.clock is not local.clock
        or executor.step_records is not local.step_records
        or executor.step_results is not local.step_results
        or executor.step_sink is not local.step_sink
        or executor.config is not local.config
    ):
        raise RuntimeError("independent executor aliases do not name one runtime")
    if type(executor.step_sink) is not HtsimStepSink:
        raise NotImplementedError(
            "independent completion requires declared local service (CORE-70)"
        )
    if executor.step_sink.config.provider is not executor.compute_provider:
        raise RuntimeError("independent executor and sink must share the compute provider")
    local._validate_host_model_selection()
    if composition is None:
        executor.step_sink.validate_deferred_mode()
    else:
        executor.step_sink.validate_independent_composition(
            composition,
            shared_fabric=shared_fabric,
            shared_peer=shared_peer,
            shared_registration=shared_registration,
        )


def prepare_executor_step(
    executor: Any,
    scheduler_output: Any,
    *,
    engine_id: str = "engine",
    composition: IndependentCompositionPolicy | None = None,
    shared_fabric: Any = None,
    shared_peer: Any = None,
    shared_registration: Any = None,
    cancellation_authority: EngineCancellationAuthority | None = None,
    producer_retention: SimPdProducerRetentionHandle | None = None,
) -> PreparedExecutorStep:
    """Keep model output private and append only the dispatched input record."""
    from vllm.v1.outputs import ModelRunnerOutput

    validate_executor(
        executor,
        composition=composition,
        shared_fabric=shared_fabric,
        shared_peer=shared_peer,
        shared_registration=shared_registration,
    )
    if getattr(scheduler_output, "has_structured_output_requests", False):
        raise NotImplementedError("independent structured output is unavailable (VLLM-8)")
    released_ids = (
        ()
        if producer_retention is None
        else producer_retention.peek_pending_release_internal_ids()
    )
    translated = executor._runtime.translate(scheduler_output)
    if executor.replay is not None:
        if translated.record.scheduled:
            ordered, by_id, decisions, _ = executor.replay._plan_sample(
                translated.req_ids, translated.produces_token, scheduler_output
            )
            sampled = [[] if token_id is None else [token_id] for _, token_id in decisions]
            req_ids = ordered
        else:
            if getattr(scheduler_output, "finished_req_ids", None):
                executor.replay.validate_completions(scheduler_output)
            req_ids, by_id, sampled = [], {}, []
    elif translated.record.scheduled:
        req_ids, by_id, sampled = executor._sample_output_fields(
            translated, scheduler_output
        )
    else:
        req_ids, by_id, sampled = [], {}, []

    kv_out = None
    if released_ids:
        from vllm.v1.outputs import KVConnectorOutput

        kv_out = KVConnectorOutput(finished_sending=set(released_ids))

    if translated.record.scheduled:
        kwargs: dict[str, Any] = {
            "req_ids": req_ids,
            "req_id_to_index": by_id,
            "sampled_token_ids": sampled,
        }
        if kv_out is not None:
            kwargs["kv_connector_output"] = kv_out
        output = ModelRunnerOutput(**kwargs)
    elif kv_out is not None:
        output = ModelRunnerOutput(
            req_ids=[], req_id_to_index={}, kv_connector_output=kv_out
        )
    else:
        output = executor._empty_output()

    use_dynamic = composition is not None and _needs_dynamic_sink(
        executor.step_sink,
        shared_fabric=shared_fabric,
        shared_peer=shared_peer,
        shared_registration=shared_registration,
    )
    if use_dynamic:
        price: DeferredStepPrice | DynamicDeferredStep = (
            executor.step_sink.prepare_dynamic_independent(
                translated.record,
                engine_id=engine_id,
                composition=composition,
                shared_fabric=shared_fabric,
                shared_peer=shared_peer,
                shared_registration=shared_registration,
                cancellation_authority=cancellation_authority,
                allow_connector_release_drain=bool(released_ids),
            )
        )
    elif released_ids and not translated.record.scheduled:
        # Static zero-service producer-block release drain.
        sink = executor.step_sink
        sink.validate_independent_composition(composition)
        from dataclasses import replace as _dc_replace

        from simllm.backends.step_sink import _SimulatedStep

        sim = _SimulatedStep(
            result=StepResult(
                translated.record.step_index, 0, translated.record.virtual_time_ps
            ),
            outcome=None,
            locality_outcome=None,
            collective_timing_outcome=None,
            collective_floor_timing_outcome=None,
            dependency_cross_check_report=None,
        )
        price = DeferredStepPrice(
            sink,
            sink.config,
            sink.config.provider,
            translated.record,
            _dc_replace(sim),
            sink._deferred_state(),
            value_snapshot(translated.record),
            value_snapshot(sim),
            sink._deferred_publications(),
            sink._deferred_bindings(),
        )
    else:
        price = executor.step_sink.prepare_deferred(translated.record)

    # Strictly snapshot native inputs before publishing even the input record.
    native_value_snapshot(scheduler_output)
    native_value_snapshot(output)
    executor.step_records.append(translated.record)
    if executor._runtime.record_stream is not None:
        executor._runtime.record_stream.append(translated.record)
    return PreparedExecutorStep(
        executor,
        scheduler_output,
        translated,
        price,
        output,
        released_sending_ids=released_ids,
        producer_retention=producer_retention,
    )


def _publish_executor_step(
    prepared: PreparedExecutorStep,
    runtime: EngineStepRuntime,
    receipt: EngineStepReceipt,
    expected_result: StepResult,
) -> Any:
    executor = prepared.executor
    runtime.claim_publication(
        receipt,
        publisher=executor,
        payload=prepared,
        record=prepared.translated.record,
        result=expected_result,
    )
    if isinstance(prepared.price, DynamicDeferredStep):
        result = executor.step_sink.publish_dynamic_independent(
            prepared.price, runtime, receipt
        )
    else:
        result = executor.step_sink.publish_deferred(prepared.price, runtime, receipt)
    if executor.replay is not None:
        if prepared.translated.record.scheduled:
            req_ids, by_id, sampled = executor.replay.sample(
                prepared.translated.req_ids,
                prepared.translated.produces_token,
                prepared.scheduler_output,
            )
            if (
                req_ids != prepared.model_output.req_ids
                or by_id != prepared.model_output.req_id_to_index
                or sampled != prepared.model_output.sampled_token_ids
            ):
                raise RuntimeError(
                    "replay token output changed between submission and due retirement"
                )
        elif getattr(prepared.scheduler_output, "finished_req_ids", None):
            executor.replay.observe_completions(prepared.scheduler_output)
    if prepared.producer_retention is not None and prepared.released_sending_ids:
        prepared.producer_retention.commit_released_internal_ids(
            prepared.released_sending_ids, runtime.clock.now_ps
        )
    executor.step_results.append(result)
    if executor._runtime.result_stream is not None:
        executor._runtime.result_stream.append(result)
    executor._pending_output = prepared.model_output
    return prepared.model_output


def native_engine_state(frontend: Any) -> dict:
    """Read request/cache identities without advancing either native lifecycle."""
    core = frontend.engine_core.engine_core
    scheduler = core.scheduler
    manager = scheduler.kv_cache_manager
    coordinator = manager.coordinator
    pool = coordinator.block_pool
    requests = {}
    for request_id, request in scheduler.requests.items():
        requests[request_id] = {
            "status": request.status.name,
            "num_computed_tokens": request.num_computed_tokens,
            "num_in_flight_tokens": request.num_in_flight_tokens,
            "output_token_ids": list(request.output_token_ids),
            "all_token_ids": list(request.all_token_ids),
            "stop_reason": request.stop_reason,
            "kv_transfer_params": deepcopy(request.kv_transfer_params),
        }
    visible = {}
    for request_id, request in frontend.output_processor.request_states.items():
        visible[request_id] = {
            "external_request_id": request.external_req_id,
            "output_token_ids": list(request.detokenizer.output_token_ids),
            "is_prefilling": request.is_prefilling,
            "sent_tokens_offset": request.sent_tokens_offset,
        }
    cache = {
        "groups": [
            {
                request_id: [block.block_id for block in blocks]
                for request_id, blocks in manager.req_to_blocks.items()
            }
            for manager in coordinator.single_type_managers
        ],
        "blocks": [[block.block_id, block.ref_cnt] for block in pool.blocks],
        "free_queue": [
            block.block_id for block in pool.free_block_queue.get_all_free_blocks()
        ],
    }
    queues = {
        name: [request.request_id for request in getattr(scheduler, name)]
        for name in ("waiting", "running")
    }
    return {
        "requests": requests,
        "visible": visible,
        "cache": cache,
        "queues": queues,
    }


def _pending_native_values(
    frontend: Any, request_ids: tuple[str, ...], visible_ids: tuple[str, ...]
) -> tuple:
    """Freeze complete retained request values behind the native update call."""
    scheduler = frontend.engine_core.engine_core.scheduler
    requests = {}
    for request_id in request_ids:
        request = scheduler.requests.get(request_id)
        if request is None:
            requests[request_id] = None
            continue
        values = {
            name: value
            for name, value in vars(request).items()
            if name not in ("output_token_ids", "all_token_ids", "_block_hasher")
        }
        values["output_token_ids"] = list(request.output_token_ids)
        values["all_token_ids"] = list(request.all_token_ids)
        hasher = getattr(request, "_block_hasher", None)
        values["_block_hasher_binding"] = (
            id(hasher),
            id(getattr(hasher, "__code__", None)),
        )
        requests[request_id] = values
    visible = {}
    for request_id in visible_ids:
        request = frontend.output_processor.request_states.get(request_id)
        if request is None:
            visible[request_id] = None
            continue
        values = dict(vars(request))
        for name in ("detokenizer", "logprobs_processor"):
            member = values.get(name)
            if member is not None:
                values[name] = (
                    type(member).__module__,
                    type(member).__qualname__,
                    vars(member),
                )
        visible[request_id] = values
    return native_value_snapshot((requests, visible, scheduler.max_model_len))


class NativeEngineCompletion:
    """Bind one native step callback to the existing shared completion runtime."""

    def __init__(
        self,
        engine: Any,
        runtime: EngineStepRuntime,
        *,
        observer: Callable[[str, Any, dict], None] | None = None,
        composition: IndependentCompositionPolicy | None = None,
        shared_fabric: Any = None,
        shared_peer: Any = None,
        shared_registration: Any = None,
        producer_retention: SimPdProducerRetentionHandle | None = None,
        cancellation_authority: EngineCancellationAuthority | None = None,
        race_abort_observer: Callable[[str, CancellationResolution], None] | None = None,
    ):
        from vllm import __version__
        from vllm.v1.engine.core_client import InprocClient

        self.engine = engine
        self.runtime = runtime
        self.observer = observer
        self._race_abort_observer = race_abort_observer
        self.composition = (
            runtime.composition if composition is None else composition
        )
        if (
            self.composition is not None
            and runtime.composition is not None
            and self.composition != runtime.composition
        ):
            raise ValueError(
                "bridge composition disagrees with EngineStepRuntime composition"
            )
        if cancellation_authority is not None:
            if not isinstance(cancellation_authority, EngineCancellationAuthority):
                raise TypeError(
                    "cancellation_authority must be EngineCancellationAuthority or None"
                )
            if (
                self.composition is None
                or not self.composition.allow_pending_cancellation
            ):
                self._fail(
                    "cancellation authority requires allow_pending_cancellation=True (CORE-69)"
                )
            if (
                cancellation_authority.runtime is not runtime
                or cancellation_authority.clock is not runtime.clock
            ):
                self._fail(
                    "cancellation authority belongs to a foreign runtime or clock (CORE-69)"
                )
            self.cancellation_authority: EngineCancellationAuthority | None = (
                cancellation_authority
            )
        elif (
            self.composition is not None
            and self.composition.allow_pending_cancellation
        ):
            if runtime.cancellation_authority is None:
                self._fail(
                    "EngineStepRuntime is missing its cancellation authority (CORE-69)"
                )
            self.cancellation_authority = runtime.cancellation_authority
        else:
            self.cancellation_authority = None

        self.shared_fabric = shared_fabric
        self.shared_peer = shared_peer
        self.shared_registration = shared_registration
        self.producer_retention = producer_retention
        self.frontend = engine.llm.llm_engine
        self.client = self.frontend.engine_core
        if __version__ != PINNED_VLLM_VERSION or type(self.client) is not InprocClient:
            raise NotImplementedError(
                f"independent completion requires in-process vLLM {PINNED_VLLM_VERSION} (CORE-70)"
            )
        self.core = self.client.engine_core
        if getattr(self.core.scheduler, "_simllm_mutated_terminal", None) is not None:
            self._fail(
                "cannot bind NativeEngineCompletion to a failed mutated scheduler (CORE-69)"
            )
        self.executor = engine.executor
        self._delivery: tuple[
            PreparedExecutorStep, EngineStepReceipt, StepResult
        ] | None = None
        self._original_step = self.core.step_fn
        if self._original_step != self.core.step:
            raise NotImplementedError(
                "independent completion requires the native synchronous step (VLLM-10)"
            )
        self._validate_mode()
        if self.cancellation_authority is not None:
            self.cancellation_authority.register_engine(self.engine.engine_id)
        self._orig_frontend_abort = self.frontend.abort_request
        self._orig_frontend_reset_prefix = self.frontend.reset_prefix_cache
        self._orig_frontend_reset_mm = self.frontend.reset_mm_cache
        self._orig_frontend_reset_encoder = self.frontend.reset_encoder_cache
        self._orig_core_abort = self.core.abort_requests
        self._orig_core_reset_prefix = self.core.reset_prefix_cache
        self._orig_core_reset_mm = self.core.reset_mm_cache
        self._orig_core_reset_encoder = self.core.reset_encoder_cache
        self._in_authority_dispatch = False
        self._aborted_terminal_reason: str | None = None
        self._known_external_to_internal: dict[str, tuple[str, ...]] = {}
        self._known_internal_to_external: dict[str, str] = {}
        self._naturally_completed_external: dict[str, int] = {}
        self._pending_scheduled_internal_ids: frozenset[str] = frozenset()
        self._sync_known_requests()
        self._restorations: list[tuple[object, str, bool, Any]] = []
        try:
            self._replace(self.core, "step_fn", self._retire_native)
            for owner, names in (
                (
                    self.frontend,
                    (
                        "abort_request",
                        "reset_prefix_cache",
                        "reset_mm_cache",
                        "reset_encoder_cache",
                        "sleep",
                    ),
                ),
                (
                    self.core,
                    (
                        "abort_requests",
                        "reset_prefix_cache",
                        "reset_mm_cache",
                        "reset_encoder_cache",
                        "shutdown",
                    ),
                ),
            ):
                for name in names:
                    original = getattr(owner, name)

                    def guarded(
                        *args,
                        _original=original,
                        _owner=owner,
                        _name=name,
                        **kwargs,
                    ):
                        if self._aborted_terminal_reason is not None:
                            raise RuntimeError(
                                "cannot operate on failed mutated native scheduler (CORE-69): "
                                + self._aborted_terminal_reason
                            )
                        if self._in_authority_dispatch or self._delivery is not None:
                            return _original(*args, **kwargs)
                        if self.cancellation_authority is None:
                            if self.pending is not None:
                                self._fail(
                                    "pending native work cannot " + _name + " (CORE-69)"
                                )
                            return _original(*args, **kwargs)
                        self.cancellation_authority.validate_owner(
                            engine_id=self.engine.engine_id,
                            runtime=self.runtime,
                            clock=self.runtime.clock,
                        )
                        if _name in ("sleep", "shutdown"):
                            if self.pending is not None:
                                self._fail(
                                    "pending native work cannot " + _name + " (CORE-69)"
                                )
                            return _original(*args, **kwargs)
                        if _name == "abort_request":
                            self.cancel_requests(*args, **kwargs)
                            return None
                        if _name == "abort_requests":
                            target_ids = (
                                args[0] if args else kwargs.get("request_ids", ())
                            )
                            self.cancel_requests(target_ids, internal=True)
                            return None
                        return self._handle_cache_reset(
                            _name, _owner is self.frontend, *args, **kwargs
                        )

                    self._replace(owner, name, guarded)
            self._source_bindings = self._read_bindings()
        except BaseException:
            self._restore()
            raise

    @property
    def pending(self) -> EngineStepReceipt | DynamicEngineStepReceipt | None:
        return self.runtime.pending_for(self.engine.engine_id)

    @property
    def has_work(self) -> bool:
        """Include the native scheduler's completion-bearing zero-work drain."""
        if self.producer_retention is None:
            return self.core.scheduler.has_requests()
        if self.producer_retention.has_pending_release:
            return True
        scheduler = self.core.scheduler
        if (
            scheduler.running
            or getattr(scheduler, "finished_req_ids", None)
            or getattr(scheduler, "skipped_waiting", None)
        ):
            return True
        if scheduler.waiting:
            head = scheduler.waiting[0]
            block_size = int(
                getattr(self.frontend.vllm_config.cache_config, "block_size", 16) or 16
            )
            num_tokens = int(getattr(head, "num_tokens", 1) or 1)
            needed_blocks = (num_tokens + block_size - 1) // block_size
            pool = scheduler.kv_cache_manager.coordinator.block_pool
            if hasattr(pool, "get_num_free_blocks"):
                free_blocks = int(pool.get_num_free_blocks())
            else:
                free_blocks = len(pool.free_block_queue.get_all_free_blocks())
            if free_blocks >= needed_blocks:
                return True
            return not self.producer_retention.has_in_flight
        return False

    def _fail(self, reason: str) -> None:
        self.runtime.invalidate(reason)
        raise RuntimeError(reason)

    def _replace(self, owner: object, name: str, value: Any) -> None:
        self._restorations.append(
            (owner, name, name in vars(owner), getattr(owner, name))
        )
        setattr(owner, name, value)

    def _validate_mode(self) -> None:
        validate_executor(
            self.executor,
            composition=self.composition,
            shared_fabric=self.shared_fabric,
            shared_peer=self.shared_peer,
            shared_registration=self.shared_registration,
        )
        if (
            self.executor.clock is not self.runtime.clock
            or self.core.model_executor is not self.executor
            or self.engine.step_sink is not self.executor.step_sink
        ):
            self._fail("native engine, executor, sink or clock binding disagrees")
        config = self.frontend.vllm_config
        parallel, scheduler = config.parallel_config, config.scheduler_config
        if self.composition is None:
            if (
                parallel.pipeline_parallel_size != 1
                or parallel.data_parallel_size != 1
                or parallel.tensor_parallel_size != self.executor.world_size
                or scheduler.async_scheduling
                or scheduler.policy != "fcfs"
                or scheduler.max_num_seqs != 1
                or self.core.async_scheduling
                or self.core.log_stats
                or self.frontend.log_stats
                or config.speculative_config is not None
                or self.core.check_for_draft_tokens
            ):
                raise NotImplementedError(
                    "independent completion requires synchronous single-sequence TP service (CORE-70)"
                )
            for request in self.core.scheduler.requests.values():
                if (
                    request.structured_output_request is not None
                    or request.mm_features
                    or request.pooling_params is not None
                    or request.lora_request is not None
                    or request.prompt_embeds is not None
                    or request.resumable
                ):
                    raise NotImplementedError(
                        "unsupported independent native request (CORE-70, VLLM-8)"
                    )
            return

        # Opted-in CORE-70 validation routes VLLM-8 and VLLM-10 to their owners.
        if (
            parallel.pipeline_parallel_size != 1
            or scheduler.async_scheduling
            or self.core.async_scheduling
        ):
            raise NotImplementedError(
                "independent pipeline-parallel or async scheduling remains VLLM-10"
            )
        if config.speculative_config is not None or self.core.check_for_draft_tokens:
            raise NotImplementedError(
                "independent speculative decoding remains VLLM-8"
            )
        if self.core.log_stats or self.frontend.log_stats or scheduler.policy != "fcfs":
            raise NotImplementedError(
                "independent completion requires disabled wall-clock stats and fcfs policy (CORE-70)"
            )
        if not self.composition.allow_multi_sequence and (
            scheduler.max_num_seqs != 1
            or scheduler.enable_chunked_prefill
            or config.cache_config.enable_prefix_caching
        ):
            raise NotImplementedError(
                "independent multi-sequence or chunked/prefix scheduling requires allow_multi_sequence=True (CORE-70)"
            )
        if scheduler.max_num_seqs < 1:
            raise ValueError("scheduler.max_num_seqs must be positive")
        if self.composition.allow_native_extensions:
            if (
                parallel.data_parallel_size < 1
                or parallel.tensor_parallel_size * parallel.data_parallel_size
                != self.executor.world_size
            ):
                raise NotImplementedError(
                    "independent parallel geometry disagrees with executor world_size (CORE-70)"
                )
        elif (
            parallel.data_parallel_size != 1
            or parallel.tensor_parallel_size != self.executor.world_size
        ):
            raise NotImplementedError(
                "independent data-parallel geometry requires allow_native_extensions=True (CORE-70)"
            )
        for request in self.core.scheduler.requests.values():
            if request.structured_output_request is not None:
                raise NotImplementedError(
                    "independent structured output is unavailable (VLLM-8)"
                )
            if not self.composition.allow_native_extensions and (
                request.mm_features
                or request.pooling_params is not None
                or request.lora_request is not None
                or request.prompt_embeds is not None
                or request.resumable
            ):
                raise NotImplementedError(
                    "unsupported independent native request (CORE-70, VLLM-8)"
                )

    def _selected_values(self) -> tuple:
        config = self.frontend.vllm_config
        parallel, scheduler = config.parallel_config, config.scheduler_config
        return (
            id(config),
            id(config.parallel_config),
            id(config.scheduler_config),
            parallel.tensor_parallel_size,
            parallel.pipeline_parallel_size,
            parallel.data_parallel_size,
            scheduler.max_num_seqs,
            scheduler.async_scheduling,
            scheduler.policy,
            scheduler.enable_chunked_prefill,
            config.cache_config.enable_prefix_caching,
            config.speculative_config,
            self.core.async_scheduling,
            self.core.log_stats,
            self.frontend.log_stats,
            self.core.check_for_draft_tokens,
            native_value_snapshot(vars(scheduler)),
            self.executor.config,
            self.executor.dims,
            self.executor.gpu,
            self.executor.host_model,
        )

    def _read_bindings(self) -> tuple:
        return (
            id(self.engine.llm.llm_engine),
            id(self.frontend.engine_core),
            id(self.client.engine_core),
            id(self.core.model_executor),
            id(self.core.scheduler),
            id(self.engine.executor),
            id(self.engine.step_sink),
            id(self.frontend.output_processor),
            _bindings(
                self.frontend,
                (
                    "step",
                    "abort_request",
                    "reset_prefix_cache",
                    "reset_mm_cache",
                    "reset_encoder_cache",
                    "sleep",
                ),
            ),
            _bindings(self.client, ("get_output", "abort_requests")),
            _bindings(
                self.core,
                (
                    "step_fn",
                    "post_step",
                    "_should_throttle_prefills",
                    "capture_iteration_details",
                    "log_error_detail",
                    "_process_aborts_queue",
                    "_attach_iteration_details",
                    "abort_requests",
                    "reset_prefix_cache",
                    "reset_mm_cache",
                    "reset_encoder_cache",
                    "shutdown",
                ),
            ),
            _bindings(
                self.core.scheduler,
                (
                    "schedule",
                    "get_grammar_bitmask",
                    "update_from_output",
                    "has_requests",
                ),
            ),
            _bindings(
                self.frontend.output_processor,
                ("process_outputs", "update_scheduler_stats"),
            ),
        )

    def _sync_known_requests(self) -> None:
        request_states = getattr(
            getattr(self.frontend, "output_processor", None), "request_states", {}
        )
        for internal_id, req_state in request_states.items():
            ext_id = getattr(req_state, "external_req_id", internal_id)
            if not isinstance(ext_id, str) or not ext_id.strip():
                ext_id = str(internal_id)
            self._known_internal_to_external[internal_id] = ext_id
            prev = self._known_external_to_internal.get(ext_id, ())
            if internal_id not in prev:
                self._known_external_to_internal[ext_id] = (*prev, internal_id)
        for internal_id in getattr(self.core.scheduler, "requests", {}):
            if internal_id not in self._known_internal_to_external:
                self._known_internal_to_external[internal_id] = internal_id
                prev = self._known_external_to_internal.get(internal_id, ())
                if internal_id not in prev:
                    self._known_external_to_internal[internal_id] = (
                        *prev,
                        internal_id,
                    )

    def _request_holds_blocks(self, internal_id: str | None) -> bool:
        if internal_id is None:
            return False
        coordinator = self.core.scheduler.kv_cache_manager.coordinator
        return any(
            bool(mgr.req_to_blocks.get(internal_id))
            for mgr in coordinator.single_type_managers
        )

    def _execute_native_abort_internal(
        self, internal_id: str | None, *, external_id: str
    ) -> None:
        prev = self._in_authority_dispatch
        self._in_authority_dispatch = True
        try:
            proc = self.frontend.output_processor
            if hasattr(proc, "abort_requests"):
                if internal_id is not None and internal_id in proc.request_states:
                    proc.abort_requests([internal_id], internal=True)
                else:
                    proc.abort_requests([external_id], internal=False)
            elif internal_id is not None:
                proc.request_states.pop(internal_id, None)
            if internal_id is not None:
                self._orig_core_abort([internal_id])
        finally:
            self._in_authority_dispatch = prev

    def cancel_requests(
        self,
        request_ids: str | Iterable[str],
        internal: bool = False,
    ) -> tuple[CancellationResolution | None, ...]:
        """Stage or resolve request cancellations through EngineCancellationAuthority."""
        if self._aborted_terminal_reason is not None:
            raise RuntimeError(
                "cannot cancel on failed mutated native scheduler (CORE-69): "
                + self._aborted_terminal_reason
            )
        if self.cancellation_authority is None:
            if self.pending is not None:
                self._fail("pending native work cannot abort_request (CORE-69)")
            raise NotImplementedError(
                "EngineCancellationAuthority requires allow_pending_cancellation=True (CORE-69)"
            )
        self.cancellation_authority.validate_owner(
            engine_id=self.engine.engine_id,
            runtime=self.runtime,
            clock=self.runtime.clock,
        )
        self._sync_known_requests()
        if isinstance(request_ids, str):
            raw_ids = [request_ids]
        elif isinstance(request_ids, Iterable):
            raw_ids = list(request_ids)
        else:
            raise TypeError(
                "request_ids must be a string or iterable of strings (CORE-69)"
            )
        if not raw_ids:
            raise ValueError(
                "cancellation request_ids must contain at least one nonblank request_id (CORE-69)"
            )

        resolved_targets: list[tuple[str, tuple[str, ...]]] = []
        for item in raw_ids:
            EngineCancellationAuthority.validate_request_id(item)
            if internal:
                ext_id = self._known_internal_to_external.get(item)
                if ext_id is None:
                    raise ValueError(
                        f"unknown internal cancellation request_id {item!r} (CORE-69)"
                    )
                resolved_targets.append((ext_id, (item,)))
            else:
                internal_tuple = self._known_external_to_internal.get(item)
                if internal_tuple is None:
                    raise ValueError(
                        f"unknown cancellation request_id {item!r} (CORE-69)"
                    )
                resolved_targets.append((item, internal_tuple))

        outcomes: list[CancellationResolution | None] = []
        engine_id = self.engine.engine_id
        for ext_id, internal_tuple in resolved_targets:
            if self.cancellation_authority.check_or_record_duplicate(
                engine_id, ext_id
            ):
                outcomes.append(
                    self.cancellation_authority.resolution_for(engine_id, ext_id)
                )
                continue
            active_internal = next(
                (
                    iid
                    for iid in reversed(internal_tuple)
                    if iid in self.core.scheduler.requests
                ),
                None,
            )
            if active_internal is None and ext_id in self._naturally_completed_external:
                outcomes.append(
                    self.cancellation_authority.resolve_immediate(
                        engine_id=engine_id,
                        request_id=ext_id,
                        internal_request_id=internal_tuple[-1],
                        outcome="late_after_completion",
                        step_index=None,
                        cache_released_at_ps=None,
                    )
                )
                continue
            target_internal = (
                active_internal if active_internal is not None else internal_tuple[-1]
            )
            pending_rcpt = self.pending
            if pending_rcpt is not None:
                is_scheduled = target_internal in self._pending_scheduled_internal_ids
                due_race = bool(
                    is_scheduled
                    and pending_rcpt.completed_at_ps is not None
                    and pending_rcpt.completed_at_ps == self.runtime.clock.now_ps
                )
                self.cancellation_authority.stage_cancellation(
                    engine_id=engine_id,
                    request_id=ext_id,
                    internal_request_id=target_internal,
                    step_index=pending_rcpt.step_index,
                    due_race=due_race,
                    is_scheduled_in_step=is_scheduled,
                )
                outcomes.append(None)
                continue

            had_blocks = self._request_holds_blocks(active_internal)
            self._execute_native_abort_internal(active_internal, external_id=ext_id)
            outcomes.append(
                self.cancellation_authority.resolve_immediate(
                    engine_id=engine_id,
                    request_id=ext_id,
                    internal_request_id=target_internal,
                    outcome="cancelled_waiting_before_schedule",
                    step_index=None,
                    cache_released_at_ps=(
                        self.runtime.clock.now_ps if had_blocks else None
                    ),
                )
            )
        return tuple(outcomes)

    def _execute_cache_reset_now(
        self,
        operation: str,
        *,
        via_frontend: bool,
        reset_running_requests: bool = False,
        reset_connector: bool = False,
    ) -> bool:
        prev = self._in_authority_dispatch
        self._in_authority_dispatch = True
        try:
            if operation == "reset_prefix_cache":
                fn = (
                    self._orig_frontend_reset_prefix
                    if via_frontend
                    else self._orig_core_reset_prefix
                )
                return bool(
                    fn(
                        reset_running_requests=reset_running_requests,
                        reset_connector=reset_connector,
                    )
                )
            if operation == "reset_mm_cache":
                fn = (
                    self._orig_frontend_reset_mm
                    if via_frontend
                    else self._orig_core_reset_mm
                )
                fn()
                return True
            if operation == "reset_encoder_cache":
                fn = (
                    self._orig_frontend_reset_encoder
                    if via_frontend
                    else self._orig_core_reset_encoder
                )
                fn()
                return True
            raise ValueError(f"unsupported reset operation {operation!r}")
        finally:
            self._in_authority_dispatch = prev

    def _handle_cache_reset(
        self,
        operation: str,
        via_frontend: bool,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        assert self.cancellation_authority is not None
        reset_running = False
        reset_conn = False
        if operation == "reset_prefix_cache":
            if len(args) > 2:
                raise TypeError("reset_prefix_cache accepts at most 2 positional arguments")
            reset_running = (
                args[0]
                if len(args) >= 1
                else kwargs.get("reset_running_requests", False)
            )
            reset_conn = (
                args[1] if len(args) >= 2 else kwargs.get("reset_connector", False)
            )
            if type(reset_running) is not bool or type(reset_conn) is not bool:
                raise TypeError("reset_prefix_cache flags must be booleans")
        elif args or kwargs:
            raise TypeError(f"{operation} takes no arguments")

        pending_rcpt = self.pending
        if pending_rcpt is not None:
            self.cancellation_authority.stage_reset(
                engine_id=self.engine.engine_id,
                operation=operation,
                step_index=pending_rcpt.step_index,
                reset_running_requests=reset_running,
                reset_connector=reset_conn,
            )
            return False

        now_ps = self.runtime.clock.now_ps
        ok = self._execute_cache_reset_now(
            operation,
            via_frontend=via_frontend,
            reset_running_requests=reset_running,
            reset_connector=reset_conn,
        )
        self.cancellation_authority.record_reset_resolution(
            engine_id=self.engine.engine_id,
            operation=operation,
            requested_at_ps=now_ps,
            resolved_at_ps=now_ps,
            step_index=None,
            deferred_from_pending=False,
            succeeded=ok,
            reset_running_requests=reset_running,
            reset_connector=reset_conn,
        )
        return ok

    def _finalize_post_due_retirement(
        self, outputs: list[Any]
    ) -> tuple[tuple[CancellationResolution, ...], tuple[ResetResolution, ...]]:
        now_ps = self.runtime.clock.now_ps
        for out in outputs or []:
            if getattr(out, "finished", False):
                req_id = getattr(out, "request_id", None)
                if isinstance(req_id, str) and req_id:
                    self._naturally_completed_external[req_id] = now_ps
        self._pending_scheduled_internal_ids = frozenset()
        if self.cancellation_authority is None:
            return (), ()
        race_resolutions: list[CancellationResolution] = []
        for staged in self.cancellation_authority.pop_staged_for_engine(
            self.engine.engine_id, due_race=True
        ):
            still_active = (
                staged.internal_request_id is not None
                and staged.internal_request_id in self.core.scheduler.requests
            )
            if not still_active:
                res = self.cancellation_authority.commit_staged_resolution(
                    staged,
                    outcome="completed_at_due_race",
                    resolved_at_ps=now_ps,
                    cache_released_at_ps=None,
                )
            else:
                had_blocks = self._request_holds_blocks(staged.internal_request_id)
                self._execute_native_abort_internal(
                    staged.internal_request_id, external_id=staged.request_id
                )
                res = self.cancellation_authority.commit_staged_resolution(
                    staged,
                    outcome="cancelled_after_due_step_race",
                    resolved_at_ps=now_ps,
                    cache_released_at_ps=(now_ps if had_blocks else None),
                )
            race_resolutions.append(res)
            if self._race_abort_observer is not None:
                self._race_abort_observer(staged.request_id, res)

        reset_resolutions: list[ResetResolution] = []
        for sr in self.cancellation_authority.pop_staged_resets(
            self.engine.engine_id
        ):
            ok = self._execute_cache_reset_now(
                sr.operation,
                via_frontend=True,
                reset_running_requests=sr.reset_running_requests,
                reset_connector=sr.reset_connector,
            )
            reset_resolutions.append(
                self.cancellation_authority.record_reset_resolution(
                    engine_id=self.engine.engine_id,
                    operation=sr.operation,
                    requested_at_ps=sr.requested_at_ps,
                    resolved_at_ps=now_ps,
                    step_index=sr.step_index,
                    deferred_from_pending=True,
                    succeeded=ok,
                    reset_running_requests=sr.reset_running_requests,
                    reset_connector=sr.reset_connector,
                )
            )
        return tuple(race_resolutions), tuple(reset_resolutions)

    def abort_on_failure(self, reason: str) -> EngineFailureRecoveryRecord:
        """Abort pending work on failure, restore frontend/core hooks, and poison scheduler retry."""
        if self.cancellation_authority is None:
            self._fail(
                "pending-step failure abort requires allow_pending_cancellation=True (CORE-69)"
            )
        assert self.cancellation_authority is not None
        if self._aborted_terminal_reason is not None:
            return self.cancellation_authority.abort_pending_on_failure(reason)
        record = self.cancellation_authority.abort_pending_on_failure(reason)
        self._aborted_terminal_reason = record.reason
        self._pending_scheduled_internal_ids = frozenset()
        self._restore()

        def _poisoned_scheduler_retry(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError(
                "cannot retry partially mutated native scheduler after pending-step failure (CORE-69): "
                + record.reason
            )

        self.core.scheduler._simllm_mutated_terminal = record.reason
        self.core.scheduler.schedule = _poisoned_scheduler_retry
        self.core.scheduler.update_from_output = _poisoned_scheduler_retry
        return record

    def _observe(self, phase: str, outputs: list[Any] | None = None) -> None:
        if self.observer is not None:
            state = native_engine_state(self.frontend)
            state["emitted"] = [
                {
                    "request_id": output.request_id,
                    "finished": output.finished,
                    "token_ids": list(output.outputs[0].token_ids),
                    "kv_transfer_params": deepcopy(output.kv_transfer_params),
                }
                for output in (outputs or [])
            ]
            self.observer(phase, self.engine, state)

    def submit(
        self, consume_outputs: Callable[[list[Any], Any], None]
    ) -> EngineStepReceipt | DynamicEngineStepReceipt:
        """Schedule once; only the core due callback may reveal its output."""
        if self._aborted_terminal_reason is not None:
            raise RuntimeError(
                "cannot retry partially mutated native scheduler after pending-step failure (CORE-69): "
                + self._aborted_terminal_reason
            )
        if getattr(self.core.scheduler, "_simllm_mutated_terminal", None) is not None:
            self._fail(
                "cannot submit to failed mutated native scheduler (CORE-69): "
                + str(self.core.scheduler._simllm_mutated_terminal)
            )
        try:
            self._sync_known_requests()
            next_due = self.runtime.next_completion_ps
            if self.pending is not None:
                self._fail("native engine already has pending work")
            if next_due == self.runtime.clock.now_ps:
                self._fail("existing native completions must retire before submission")
            self._validate_mode()
            if self._read_bindings() != self._source_bindings:
                self._fail("native source or owner binding changed")
            if not self.has_work:
                self._fail("native engine has no request or completion to schedule")
            if self.executor.replay is not None:
                visible_states = self.frontend.output_processor.request_states
                for internal_id, req in self.core.scheduler.requests.items():
                    vis = visible_states.get(internal_id)
                    joined_candidate = (
                        internal_id
                        if vis is None
                        else str(getattr(vis, "external_req_id", internal_id))
                    )
                    joined_id = self.executor.replay.bind_runtime_request_id(
                        internal_id, joined_candidate
                    )
                    if internal_id not in self.executor.replay._completed:
                        self.executor.replay._validate_sampling_contract(
                            internal_id,
                            joined_id,
                            getattr(req, "sampling_params", None),
                            int(getattr(req, "num_prompt_tokens", 0)),
                        )
            self._observe("before-submit")
            if (
                self.producer_retention is not None
                and self.producer_retention.has_pending_release
            ):
                from vllm.v1.core.sched.output import SchedulerOutput

                scheduler_output = SchedulerOutput.make_empty()
            else:
                scheduler_output = self.core.scheduler.schedule(
                    self.core._should_throttle_prefills()
                )
            if (
                self.composition is None
                and self.shared_fabric is None
                and self.shared_peer is None
                and self.shared_registration is None
                and self.producer_retention is None
            ):
                prepared = self.executor.prepare_independent(scheduler_output)
            else:
                prepared = prepare_executor_step(
                    self.executor,
                    scheduler_output,
                    engine_id=self.engine.engine_id,
                    composition=self.composition,
                    shared_fabric=self.shared_fabric,
                    shared_peer=self.shared_peer,
                    shared_registration=self.shared_registration,
                    cancellation_authority=self.cancellation_authority,
                    producer_retention=self.producer_retention,
                )
            self._pending_scheduled_internal_ids = frozenset(
                item.request_id for item in prepared.translated.record.scheduled
            )
            self._sync_known_requests()
            grammar_output = self.core.scheduler.get_grammar_bitmask(scheduler_output)
            if grammar_output is not None:
                self._fail("independent native grammar output must be absent (VLLM-8)")
            native_after_submit = native_engine_state(self.frontend)
            native_state = value_snapshot(native_after_submit)
            request_ids = tuple(native_after_submit["requests"])
            visible_ids = tuple(native_after_submit["visible"])
            pending_reader = _pending_native_values
            pending_values = pending_reader(self.frontend, request_ids, visible_ids)
            selected_values = value_snapshot(self._selected_values())
            source_bindings = self._source_bindings
            binding_reader = NativeEngineCompletion._read_bindings
            selection_reader = NativeEngineCompletion._selected_values

            def guard() -> None:
                if binding_reader(self) != source_bindings:
                    self._fail("pending native source or owner binding changed")
                if value_snapshot(selection_reader(self)) != selected_values:
                    self._fail("pending native selected configuration changed")
                current = native_engine_state(self.frontend)
                new_ids = set(current["requests"]) - set(request_ids)
                prior_waiting = native_after_submit["queues"]["waiting"]
                added_waiting = current["queues"]["waiting"][len(prior_waiting) :]
                if (
                    current["queues"]["waiting"][: len(prior_waiting)] != prior_waiting
                    or len(added_waiting) != len(new_ids)
                    or set(added_waiting) != new_ids
                    or set(current["visible"]) - set(visible_ids) != new_ids
                    or any(
                        current["requests"][key]["status"] != "WAITING"
                        or current["requests"][key]["num_computed_tokens"] != 0
                        or current["requests"][key]["num_in_flight_tokens"] != 0
                        or current["requests"][key]["output_token_ids"]
                        or current["visible"][key]["output_token_ids"]
                        for key in new_ids
                    )
                ):
                    self._fail(
                        "new native admission changed waiting order or executed before scheduling"
                    )
                current["queues"]["waiting"] = prior_waiting
                current["requests"] = {
                    key: current["requests"].get(key)
                    for key in native_after_submit["requests"]
                }
                current["visible"] = {
                    key: current["visible"].get(key)
                    for key in native_after_submit["visible"]
                }
                if value_snapshot(current) != native_state:
                    self._fail(
                        "native request or cache state changed before due completion"
                    )
                if pending_reader(self.frontend, request_ids, visible_ids) != pending_values:
                    self._fail(
                        "native pending request values changed before due completion"
                    )
                prepared.price.validate()

            if isinstance(prepared.price, DynamicDeferredStep):
                dyn_step = prepared.price

                def publish_dynamic(
                    resolved_receipt: EngineStepReceipt, result: StepResult
                ) -> None:
                    self._observe("before-retire")
                    guard()
                    self._delivery = (prepared, resolved_receipt, result)
                    try:
                        outputs = self.frontend.step()
                        consume_outputs(outputs, prepared.translated.record)
                        self._finalize_post_due_retirement(outputs)
                    finally:
                        self._delivery = None
                    self._observe("retired", outputs)

                dyn_receipt = self.runtime.submit_dynamic(
                    self.engine.engine_id,
                    prepared.translated.record,
                    driver=dyn_step,
                    guard=guard,
                    publish=publish_dynamic,
                    publications=(
                        PublicationBinding(self.executor, prepared, _executor_values),
                        self.executor.step_sink.dynamic_publication(dyn_step),
                    ),
                    allow_connector_release_drain=bool(prepared.released_sending_ids),
                )
                self._observe("submitted")
                return dyn_receipt

            static_price = prepared.price
            receipt: EngineStepReceipt | None = None

            def publish(result: StepResult) -> None:
                if receipt is None or result is not static_price.result:
                    self._fail("native callback lost its owned engine receipt")
                self._observe("before-retire")
                guard()
                self._delivery = (prepared, receipt, result)
                try:
                    outputs = self.frontend.step()
                    consume_outputs(outputs, prepared.translated.record)
                    self._finalize_post_due_retirement(outputs)
                finally:
                    self._delivery = None
                self._observe("retired", outputs)

            receipt = self.runtime.submit(
                self.engine.engine_id,
                prepared.translated.record,
                static_price.result,
                guard=guard,
                publish=publish,
                publications=(
                    PublicationBinding(self.executor, prepared, _executor_values),
                    self.executor.step_sink.deferred_publication(static_price),
                ),
                allow_connector_release_drain=bool(prepared.released_sending_ids),
            )
            self._observe("submitted")
            return receipt
        except Exception as error:
            self.runtime.invalidate(str(error))
            raise

    def _retire_native(self) -> tuple[dict, bool]:
        if self._delivery is None:
            self._fail("native step called outside its due engine retirement")
        prepared, receipt, expected_result = self._delivery
        scheduler_output = prepared.scheduler_output
        with (
            self.core.capture_iteration_details(scheduler_output) as iteration_details,
            self.core.log_error_detail(scheduler_output),
        ):
            model_output = _publish_executor_step(
                prepared, self.runtime, receipt, expected_result
            )
        self.core._process_aborts_queue()
        if self.cancellation_authority is not None:
            now_ps = self.runtime.clock.now_ps
            for staged in self.cancellation_authority.pop_staged_for_engine(
                self.engine.engine_id, due_race=False
            ):
                still_active = (
                    staged.internal_request_id is not None
                    and staged.internal_request_id in self.core.scheduler.requests
                )
                had_blocks = (
                    self._request_holds_blocks(staged.internal_request_id)
                    if still_active
                    else False
                )
                if still_active:
                    self._execute_native_abort_internal(
                        staged.internal_request_id, external_id=staged.request_id
                    )
                self.cancellation_authority.commit_staged_resolution(
                    staged,
                    outcome=(
                        "cancelled_inflight_at_due"
                        if staged.is_scheduled_in_step
                        else "cancelled_waiting_before_schedule"
                    ),
                    resolved_at_ps=now_ps,
                    cache_released_at_ps=(now_ps if had_blocks else None),
                )
        outputs = self.core.scheduler.update_from_output(
            scheduler_output, model_output
        )
        self.core._attach_iteration_details(outputs, iteration_details)
        return outputs, scheduler_output.total_num_scheduled_tokens > 0

    def close(self) -> None:
        if self.pending is not None:
            self._fail("pending native engine cannot close (CORE-69)")
        self._restore()

    def _restore(self) -> None:
        failures = []
        for owner, name, own, original in reversed(self._restorations):
            try:
                if own:
                    setattr(owner, name, original)
                elif name in vars(owner):
                    delattr(owner, name)
                else:
                    failures.append(name + " wrapper is missing")
            except Exception as error:  # noqa: BLE001, restore every binding before raising the collected failure.
                failures.append(name + ": " + str(error))
        self._restorations.clear()
        if failures:
            self._fail("native restoration failed: " + "; ".join(failures))
