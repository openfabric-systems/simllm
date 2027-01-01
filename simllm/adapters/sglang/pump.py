"""Drive one SGLang ``Scheduler`` synchronously, in the calling process.

SGLang runs its scheduler in an ``mp.Process`` and loads plugins inside
``run_scheduler_process``, so a driver that calls
:func:`simllm.adapters.sglang.worker.configure` in a parent process never
reaches the worker: ``configure`` is process local and says so in its own
docstring. That is why no live step sink has ever been installed on this
adapter, and why the M4 closed-loop slice covered SGLang by JSONL replay only.

This module removes the process boundary rather than trying to reach across
it. :func:`build_in_process_scheduler` constructs
``sglang.srt.managers.scheduler.Scheduler`` in the current process, after the
caller has installed the simulated worker and configured its hooks, and
:class:`SglangSchedulerPump` unrolls the body of ``Scheduler.event_loop_normal``
into a synchronous :meth:`SglangSchedulerPump.step`. A driver can then
interleave scheduler steps with an arrival gate exactly as the vLLM study
interleaves ``llm.llm_engine.step()``.

SGLang ships in-tree precedent for constructing the scheduler directly:
``srt/ray/scheduler_actor.py`` does it with no ``mp.Process`` at all.

Three facts about the pinned commit ``bfeae4e`` are load bearing here and are
recorded so a future reader can re-verify them:

- ``event_loop_normal`` reads requests, calls ``process_input_requests``, plans
  with ``get_next_batch_to_run``, runs ``run_batch`` and ``process_batch_result``
  when the plan carries a batch and ``on_idle`` when it does not, then assigns
  ``last_batch``. ``process_input_requests`` takes a plain list of already
  constructed request objects, so no ZMQ is involved in ingress.
- the loop is decorated ``@DynamicGradMode()``. A hand-rolled step must
  therefore run under ``torch.no_grad()`` or it builds autograd graphs.
- the watchdog thread treats ``scheduler.cur_batch_for_debug is not None`` as
  "busy" and uses ``forward_ct`` as its progress counter, so the pump assigns
  ``cur_batch_for_debug`` on every step exactly as the real loop does.

Generation results leave the scheduler through
``scheduler.output_streamer.send_to_detokenizer``, a ``SenderWrapper`` around a
``zmq.PUSH`` socket with nobody on the other end in this configuration. The
pump replaces that one object with :class:`SchedulerOutputCollector`, which
keeps the payloads in memory instead of encoding them, and reads finished
requests out of them. That is the pump's only mutation of scheduler state.

This module must stay importable without SGLang and without torch: every
framework import lives inside a function, and the pump itself only calls
duck-typed methods, so it can be driven against a stub scheduler in a test.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

__all__ = [
    "DisaggHandoffMetadata",
    "PumpCompletion",
    "PumpStepOutcome",
    "SchedulerOutputCollector",
    "SglangSchedulerPump",
    "SglangTpCohortPump",
    "TpRankSnapshot",
    "TpStepConsensus",
    "build_in_process_scheduler",
    "chunked_prefill_refusal",
    "read_output_batch",
    "read_output_token_ids",
    "tokenized_generate_request",
]


def chunked_prefill_refusal(
    chunked_prefill_size: Any,
    *,
    sample_identity: bool,
) -> str | None:
    """Why chunked prefill is refused for this configuration, or ``None``.

    The refusal covers the one state in which a mid-prompt row is known to be
    mis-scored: ``SIMLLM_SGLANG_SAMPLE_IDENTITY=0`` selects the pre-SGL-12
    compatibility stream, where ``num_sampled`` and ``sampled_request_ids``
    stay absent and every consumer reads the whole scheduled batch as sampled,
    so a mid-prompt chunk is counted as a generated token. That state, not
    chunked prefill itself, is the refusal condition.

    ``None`` is not a safety certificate. On the default path every record does
    carry the sampled count and identity, transcribed from the pinned
    ``process_batch_result_prefill`` rule and confirmed against the live
    in-process scheduler across chunked prefill, ``MIXED`` batches, and decode
    retraction (SGL-22), so a mid-prompt extend row is excluded from the
    sampled set. Chunked-prefill hazards outside the sampled-row rule are
    outside what this gate inspects at all.
    """

    if chunked_prefill_size is None:
        return None
    if sample_identity:
        return None
    return (
        "chunked prefill is enabled while SIMLLM_SGLANG_SAMPLE_IDENTITY=0 "
        "selects the compatibility record stream, in which "
        "StepRecord.num_sampled and sampled_request_ids stay absent and every "
        "scheduled row is read as having produced a token, so a mid-prompt "
        "extend row would silently be scored as a generated token. Keep the "
        "sampled-identity path, or disable chunked prefill. The sampled-row "
        "rule was confirmed against the live scheduler in SGL-22."
    )


@dataclass(frozen=True)
class PumpCompletion:
    """One finished request, as the scheduler published it."""

    request_id: str
    #: SGLang's own finish-reason type string, e.g. ``length`` or ``stop``
    finish_reason: str | None
    #: generated tokens the scheduler counted for this request
    output_token_count: int
    #: prompt tokens served from the radix cache
    cached_token_count: int
    #: times the scheduler retracted this request under KV pressure
    retraction_count: int


@dataclass(frozen=True)
class PumpStepOutcome:
    """What one unrolled ``event_loop_normal`` body did."""

    step_ordinal: int
    #: whether the plan carried a batch, i.e. whether a forward ran
    ran_batch: bool
    #: number of requests in that batch, zero when no batch ran
    batch_size: int
    #: the batch's forward mode as a string, ``None`` when no batch ran
    forward_mode: str | None
    completions: tuple[PumpCompletion, ...] = ()
    #: ordered request IDs in ``batch.reqs`` whose ``output_ids`` grew during
    #: ``process_batch_result`` on this step
    output_grew_request_ids: tuple[str, ...] = ()


class SchedulerOutputCollector:
    """Stand-in for the scheduler's detokenizer socket.

    ``SenderWrapper.send_output`` is the only method the scheduler calls on
    that object, and it is called with the fully built output payload. Keeping
    the payloads here costs no serialization and gives an in-process view of
    every completion, which is the one fact the worker seam cannot report
    (finish decisions are applied in ``process_batch_result``, after the
    forward returns).
    """

    def __init__(self) -> None:
        self.batches: list[Any] = []

    def send_output(self, output: Any, recv_obj: Any = None) -> None:
        del recv_obj
        self.batches.append(output)

    def drain(self) -> tuple[Any, ...]:
        """Return and clear the payloads accumulated since the last drain."""

        payloads = tuple(self.batches)
        self.batches.clear()
        return payloads


def _row(values: Any, index: int, default: Any) -> Any:
    """Read one parallel-array entry, tolerating an absent or short array."""

    if values is None:
        return default
    try:
        return values[index]
    except (IndexError, KeyError, TypeError):
        return default


def read_output_batch(payload: Any) -> tuple[PumpCompletion, ...]:
    """Project one ``BatchTokenIDOutput`` into finished-request rows.

    Every field is read with ``getattr`` so a stub with the same attribute
    names works. The payload carries parallel arrays keyed by ``rids``; a row
    whose ``finished_reasons`` entry is ``None`` is a streaming update rather
    than a completion and is skipped. SGLang spells the reason as a mapping
    with a ``type`` key at the pinned commit.
    """

    rids = getattr(payload, "rids", None)
    if not rids:
        return ()
    reasons = getattr(payload, "finished_reasons", None)
    completion_tokens = getattr(payload, "completion_tokens", None)
    cached_tokens = getattr(payload, "cached_tokens", None)
    retraction_counts = getattr(payload, "retraction_counts", None)
    rows: list[PumpCompletion] = []
    for index, request_id in enumerate(rids):
        reason = _row(reasons, index, None)
        if reason is None:
            continue
        if isinstance(reason, dict):
            reason_type = reason.get("type")
        else:
            reason_type = getattr(reason, "type", None) or str(reason)
        rows.append(
            PumpCompletion(
                request_id=str(request_id),
                finish_reason=None if reason_type is None else str(reason_type),
                output_token_count=int(_row(completion_tokens, index, 0) or 0),
                cached_token_count=int(_row(cached_tokens, index, 0) or 0),
                retraction_count=int(_row(retraction_counts, index, 0) or 0),
            )
        )
    return tuple(rows)


def read_output_token_ids(
    payload: Any,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Project one ``BatchTokenIDOutput`` into emitted token-ID chunks.

    When ``skip_tokenizer_init=True`` (the pump's in-process configuration),
    ``Scheduler.output_streamer`` populates ``output_ids`` with each request's
    newly streamed ``output_ids_through_stop`` slice. Concatenating slices per
    ``rid`` in emission order reconstructs the exact token sequence the
    scheduler published to its detokenizer channel.
    """

    rids = getattr(payload, "rids", None)
    if not rids:
        return ()
    output_ids = getattr(payload, "output_ids", None)
    if output_ids is None:
        return ()
    rows: list[tuple[str, tuple[int, ...]]] = []
    for index, request_id in enumerate(rids):
        chunk = _row(output_ids, index, None)
        if chunk is None:
            continue
        rows.append((str(request_id), tuple(int(token) for token in chunk)))
    return tuple(rows)


def _no_grad() -> Any:
    """``torch.no_grad()`` when torch is importable, else a null context.

    The real loop is decorated ``@DynamicGradMode()``. Without torch there is
    no autograd to disable and the pump is being driven against a stub.
    """

    try:
        import torch
    except ImportError:
        return contextlib.nullcontext()
    return torch.no_grad()


@dataclass(frozen=True)
class DisaggHandoffMetadata:
    """Bufferless bootstrap metadata handed to a native decode scheduler."""

    request_id: str
    bootstrap_room: int
    bootstrap_token_id: int
    cached_tokens: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a nonblank string")
        if isinstance(self.bootstrap_room, bool) or not isinstance(
            self.bootstrap_room, Integral
        ):
            raise TypeError("bootstrap_room must be a positive integer")
        if int(self.bootstrap_room) <= 0:
            raise ValueError("bootstrap_room must be positive")
        if isinstance(self.bootstrap_token_id, bool) or not isinstance(
            self.bootstrap_token_id, Integral
        ):
            raise TypeError("bootstrap_token_id must be a nonnegative integer")
        if int(self.bootstrap_token_id) < 0:
            raise ValueError("bootstrap_token_id must be nonnegative")
        if isinstance(self.cached_tokens, bool) or not isinstance(
            self.cached_tokens, Integral
        ):
            raise TypeError("cached_tokens must be a nonnegative integer")
        if int(self.cached_tokens) < 0:
            raise ValueError("cached_tokens must be nonnegative")
        object.__setattr__(self, "bootstrap_room", int(self.bootstrap_room))
        object.__setattr__(self, "bootstrap_token_id", int(self.bootstrap_token_id))
        object.__setattr__(self, "cached_tokens", int(self.cached_tokens))


def _scheduler_disaggregation_mode(scheduler: Any) -> str:
    """Normalize a stock or stub scheduler's disaggregation mode string."""

    raw = getattr(scheduler, "disaggregation_mode", None)
    if raw is None:
        return "null"
    mode = str(getattr(raw, "value", raw)).strip().lower()
    if mode not in {"null", "prefill", "decode"}:
        raise ValueError(f"unsupported scheduler disaggregation_mode {raw!r}")
    return mode


class SglangSchedulerPump:
    """One SGLang scheduler, stepped by hand.

    The pump owns no timing authority and no batching policy. It calls the
    scheduler's own methods in the order ``event_loop_normal`` (or its native
    disaggregated prefill/decode counterpart) calls them and reports what
    happened. Request admission stays with the caller, so an arrival gate on
    the worker's virtual clock decides when a request enters the framework and
    the framework alone decides what to run.
    """

    def __init__(self, scheduler: Any, *, attach_output_collector: bool = True) -> None:
        self.scheduler = scheduler
        self.step_ordinal = 0
        self.completions: list[PumpCompletion] = []
        self._submitted: set[str] = set()
        self._finished: set[str] = set()
        self._output_token_ids: dict[str, list[int]] = {}
        self._disagg_handoff_by_rid: dict[str, DisaggHandoffMetadata] = {}
        self._disagg_handoff_by_room: dict[int, DisaggHandoffMetadata] = {}
        self._decode_metadata_seeder_attached = False
        self.collector = SchedulerOutputCollector()
        if attach_output_collector:
            self._attach_output_collector()

    def _attach_output_collector(self) -> None:
        streamer = getattr(self.scheduler, "output_streamer", None)
        if streamer is None:
            raise RuntimeError(
                "scheduler has no output_streamer; the pump cannot observe "
                "completions on this build"
            )
        streamer.send_to_detokenizer = self.collector
        # The control-response path is a second socket with no listener. It is
        # never read here, so silence it rather than letting it queue payloads.
        channels = getattr(self.scheduler, "ipc_channels", None)
        sender = getattr(channels, "send_to_tokenizer", None)
        if sender is not None and hasattr(sender, "socket"):
            sender.socket = None
        if _scheduler_disaggregation_mode(self.scheduler) == "decode":
            self._attach_decode_metadata_seeder()

    def _attach_decode_metadata_seeder(self) -> None:
        if self._decode_metadata_seeder_attached:
            return
        transfer_queue = getattr(self.scheduler, "disagg_decode_transfer_queue", None)
        metadata_buffers = getattr(self.scheduler, "disagg_metadata_buffers", None)
        if transfer_queue is None or metadata_buffers is None:
            return
        original_extend = transfer_queue.extend

        def _seed_and_extend(req_conns: Sequence[Any]) -> Any:
            rows = list(req_conns)
            for decode_req in rows:
                req = getattr(decode_req, "req", None)
                rid = str(getattr(req, "rid", ""))
                room = getattr(req, "bootstrap_room", None)
                meta = self._disagg_handoff_by_rid.get(rid)
                if meta is None:
                    raise RuntimeError(
                        f"decode request {rid!r} has no registered native handoff metadata"
                    )
                if room is None or int(room) != meta.bootstrap_room:
                    raise RuntimeError(
                        f"decode request {rid!r} bootstrap_room {room!r} disagrees "
                        f"with registered room {meta.bootstrap_room}"
                    )
                idx = getattr(decode_req, "metadata_buffer_index", None)
                if idx is None or int(idx) < 0:
                    raise RuntimeError(
                        f"decode request {rid!r} has no allocated metadata_buffer_index"
                    )
                slot = int(idx)
                metadata_buffers.output_ids[slot, 0] = meta.bootstrap_token_id
                metadata_buffers.cached_tokens[slot, 0] = meta.cached_tokens
                metadata_buffers.bootstrap_room[slot, 0] = meta.bootstrap_room
                self._disagg_handoff_by_rid.pop(rid, None)
                self._disagg_handoff_by_room.pop(meta.bootstrap_room, None)
            return original_extend(rows)

        transfer_queue.extend = _seed_and_extend
        self._decode_metadata_seeder_attached = True

    def register_disagg_handoff_metadata(
        self,
        *,
        request_id: str,
        bootstrap_room: int,
        bootstrap_token_id: int,
        cached_tokens: int = 0,
    ) -> DisaggHandoffMetadata:
        """Register bufferless prefill-to-decode metadata for one bootstrap room."""

        if _scheduler_disaggregation_mode(self.scheduler) != "decode":
            raise RuntimeError(
                "register_disagg_handoff_metadata requires a decode disaggregation scheduler"
            )
        meta = DisaggHandoffMetadata(
            request_id=request_id,
            bootstrap_room=bootstrap_room,
            bootstrap_token_id=bootstrap_token_id,
            cached_tokens=cached_tokens,
        )
        existing_rid = self._disagg_handoff_by_rid.get(meta.request_id)
        if existing_rid is not None and existing_rid != meta:
            raise ValueError(
                f"request {meta.request_id!r} already has conflicting handoff metadata"
            )
        existing_room = self._disagg_handoff_by_room.get(meta.bootstrap_room)
        if existing_room is not None and existing_room != meta:
            raise ValueError(
                f"bootstrap_room {meta.bootstrap_room} is already registered to "
                f"{existing_room.request_id!r}"
            )
        self._attach_decode_metadata_seeder()
        self._disagg_handoff_by_rid[meta.request_id] = meta
        self._disagg_handoff_by_room[meta.bootstrap_room] = meta
        return meta

    @property
    def submitted_request_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._submitted))

    @property
    def finished_request_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._finished))

    @property
    def has_unfinished_requests(self) -> bool:
        """Whether a submitted request has not yet been reported finished."""

        return bool(self._submitted - self._finished)

    def output_token_ids(self, request_id: str) -> tuple[int, ...]:
        """Return the cumulative token IDs the scheduler emitted for ``request_id``."""

        return tuple(self._output_token_ids.get(request_id, ()))

    @property
    def emitted_token_ids(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        """Return cumulative emitted token IDs keyed by sorted request ID."""

        request_ids = sorted(self._submitted | set(self._output_token_ids))
        return tuple(
            (request_id, tuple(self._output_token_ids.get(request_id, ())))
            for request_id in request_ids
        )

    def submit(self, requests: Sequence[Any]) -> None:
        """Hand already tokenized requests to the scheduler.

        This is the ingress half of one event-loop body, with the ZMQ receive
        replaced by the caller's own list. The scheduler's queueing and
        admission decisions are untouched.
        """

        rows = list(requests)
        if not rows:
            return
        for request in rows:
            request_id = getattr(request, "rid", None)
            if not isinstance(request_id, str) or not request_id.strip():
                raise ValueError("every submitted request needs a nonblank rid")
            if request_id in self._submitted:
                raise ValueError(f"request {request_id!r} was submitted twice")
            self._submitted.add(request_id)
        with _no_grad():
            self.scheduler.process_input_requests(rows)

    def step(self) -> PumpStepOutcome:
        """Run one unrolled ``event_loop_normal`` (or native disagg) body.

        Mirrors the pinned loop for the scheduler's active ``DisaggregationMode``:
        plan, run and settle a batch when the plan carries one, otherwise call
        the scheduler's idle handler, then publish ``last_batch``.
        """

        scheduler = self.scheduler
        mode = _scheduler_disaggregation_mode(scheduler)
        ordinal = self.step_ordinal
        self.step_ordinal += 1
        with _no_grad():
            if mode == "prefill":
                scheduler.waiting_queue.extend(
                    scheduler.disagg_prefill_bootstrap_queue.pop_bootstrapped()
                )
                plan = scheduler.get_next_disagg_prefill_batch_to_run(
                    running_batch=scheduler.running_batch,
                    last_batch=scheduler.last_batch,
                )
                scheduler.running_batch = plan.running_batch
                batch = plan.batch_to_run
                ngram = getattr(scheduler, "ngram_embedding_manager", None)
                if ngram is not None:
                    batch = ngram.prepare_for_forward(
                        batch,
                        chunked_req=getattr(scheduler, "chunked_req", None),
                    )
                scheduler.cur_batch_for_debug = batch
                output_grew = self._execute_batch_or_idle(
                    scheduler,
                    batch,
                    prefetch_staging=bool(getattr(scheduler, "enable_staging", False)),
                )
                scheduler.process_disagg_prefill_inflight_queue()
                scheduler.last_batch = batch
            elif mode == "decode":
                if not getattr(scheduler, "_engine_paused", False):
                    scheduler.disagg_decode_prealloc_queue.prefetch_prefill_dp_rank_queries()
                scheduler.process_decode_queue()
                plan = scheduler.get_next_disagg_decode_batch_to_run(
                    running_batch=scheduler.running_batch,
                )
                scheduler.running_batch = plan.running_batch
                batch = plan.batch_to_run
                ngram = getattr(scheduler, "ngram_embedding_manager", None)
                if ngram is not None:
                    batch = ngram.prepare_for_forward(
                        batch,
                        chunked_req=getattr(scheduler, "chunked_req", None),
                    )
                scheduler.cur_batch_for_debug = batch
                output_grew = self._execute_batch_or_idle(scheduler, batch)
                scheduler.last_batch = batch
            else:
                plan = scheduler.get_next_batch_to_run(
                    running_batch=scheduler.running_batch,
                    last_batch=scheduler.last_batch,
                )
                scheduler.running_batch = plan.running_batch
                batch = plan.batch_to_run
                scheduler.cur_batch_for_debug = batch
                output_grew = self._execute_batch_or_idle(scheduler, batch)
                scheduler.last_batch = batch
        completions = self._collect()
        return PumpStepOutcome(
            step_ordinal=ordinal,
            ran_batch=bool(batch),
            batch_size=len(getattr(batch, "reqs", ()) or ()) if batch else 0,
            forward_mode=None if not batch else str(getattr(batch, "forward_mode", None)),
            completions=completions,
            output_grew_request_ids=output_grew,
        )

    @staticmethod
    def _execute_batch_or_idle(
        scheduler: Any,
        batch: Any,
        *,
        prefetch_staging: bool = False,
    ) -> tuple[str, ...]:
        if not batch:
            scheduler.on_idle()
            return ()
        if prefetch_staging:
            scheduler.maybe_prefetch_staging_for_batch(batch)
        reqs = list(getattr(batch, "reqs", ()) or ())
        before_lengths = [
            len(getattr(req, "output_ids", ()) or ()) for req in reqs
        ]
        result = scheduler.run_batch(batch)
        scheduler.process_batch_result(batch, result)
        return tuple(
            str(getattr(req, "rid", index))
            for index, (req, before) in enumerate(
                zip(reqs, before_lengths, strict=True)
            )
            if len(getattr(req, "output_ids", ()) or ()) > before
        )

    def _collect(self) -> tuple[PumpCompletion, ...]:
        rows: list[PumpCompletion] = []
        for payload in self.collector.drain():
            for request_id, chunk in read_output_token_ids(payload):
                self._output_token_ids.setdefault(request_id, []).extend(chunk)
            for completion in read_output_batch(payload):
                if completion.request_id in self._finished:
                    raise RuntimeError(
                        f"request {completion.request_id!r} finished twice"
                    )
                self._finished.add(completion.request_id)
                rows.append(completion)
        self.completions.extend(rows)
        return tuple(rows)


def tokenized_generate_request(
    *,
    request_id: str,
    input_token_ids: Sequence[int],
    max_new_tokens: int,
    tokenizer: Any = None,
    stop_token_ids: Sequence[int] | None = None,
    return_logprob: bool = False,
    bootstrap_host: str | None = None,
    bootstrap_port: int | None = None,
    bootstrap_room: int | None = None,
) -> Any:
    """Build one ``TokenizedGenerateReqInput`` the scheduler will accept.

    Mirrors ``TokenizerManager._create_tokenized_object`` at the pinned commit:
    the token ids travel as ``array("q", ...)`` and the sampling parameters must
    be normalized before the scheduler reads ``stop_strs``.
    """

    from array import array

    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("request_id must be a nonblank string")
    tokens = [int(token) for token in input_token_ids]
    if not tokens:
        raise ValueError("input_token_ids must not be empty")
    if int(max_new_tokens) <= 0:
        raise ValueError("max_new_tokens must be positive")
    bootstrap_kwargs: dict[str, Any] = {}
    if (
        bootstrap_host is not None
        or bootstrap_port is not None
        or bootstrap_room is not None
    ):
        if not isinstance(bootstrap_host, str) or not bootstrap_host.strip():
            raise ValueError("bootstrap_host must be a nonblank string")
        if (
            isinstance(bootstrap_port, bool)
            or not isinstance(bootstrap_port, Integral)
            or int(bootstrap_port) <= 0
        ):
            raise ValueError("bootstrap_port must be a positive integer")
        if (
            isinstance(bootstrap_room, bool)
            or not isinstance(bootstrap_room, Integral)
            or int(bootstrap_room) <= 0
        ):
            raise ValueError("bootstrap_room must be a positive integer")
        bootstrap_kwargs = {
            "bootstrap_host": bootstrap_host,
            "bootstrap_port": int(bootstrap_port),
            "bootstrap_room": int(bootstrap_room),
        }
    sampling_kwargs: dict[str, Any] = {
        "temperature": 0.0,
        "max_new_tokens": int(max_new_tokens),
    }
    if stop_token_ids is not None:
        sampling_kwargs["stop_token_ids"] = [int(token) for token in stop_token_ids]
    sampling_params = SamplingParams(**sampling_kwargs)
    sampling_params.normalize(tokenizer)
    return TokenizedGenerateReqInput(
        rid=request_id,
        input_text=None,
        input_ids=array("q", tokens),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=sampling_params,
        return_logprob=bool(return_logprob),
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        **bootstrap_kwargs,
    )


@contextlib.contextmanager
def _offline_environment() -> Iterator[None]:
    values = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    previous = {name: os.environ.get(name) for name in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextlib.contextmanager
def _allow_prefill_fake_transfer_backend() -> Iterator[None]:
    """Scope-limited opt-in allowing ``FakeKVManager`` on a prefill scheduler.

    Stock ``handle_pd_disaggregation`` asserts that prefill does not select
    ``disaggregation_transfer_backend="fake"``, even though
    ``PrefillBootstrapQueue`` and ``FakeKVManager`` support ``DisaggregationMode.PREFILL``
    directly. Wrapping that check only for the duration of opt-in
    ``ServerArgs`` construction leaves global SGLang argument validation
    untouched everywhere else.
    """

    import sglang.srt.arg_groups.pd_disaggregation_hook as pd_hook
    import sglang.srt.server_args as sa

    orig_pd_hook = pd_hook.handle_pd_disaggregation
    orig_sa_hook = getattr(sa, "handle_pd_disaggregation", None)

    def _wrapped(server_args: Any) -> Any:
        if (
            getattr(server_args, "disaggregation_mode", None) == "prefill"
            and getattr(server_args, "disaggregation_transfer_backend", None) == "fake"
        ):
            server_args.disaggregation_transfer_backend = "mooncake"
            try:
                return orig_pd_hook(server_args)
            finally:
                server_args.disaggregation_transfer_backend = "fake"
        return orig_pd_hook(server_args)

    pd_hook.handle_pd_disaggregation = _wrapped
    if orig_sa_hook is not None:
        sa.handle_pd_disaggregation = _wrapped
    try:
        yield
    finally:
        pd_hook.handle_pd_disaggregation = orig_pd_hook
        if orig_sa_hook is not None:
            sa.handle_pd_disaggregation = orig_sa_hook


def build_in_process_scheduler(
    *,
    model_path: str,
    device: str = "cpu",
    dtype: str = "float32",
    tp_size: int = 1,
    ep_size: int = 1,
    tp_rank: int = 0,
    moe_ep_rank: int = 0,
    port_args: Any = None,
    page_size: int = 1,
    context_length: int = 512,
    max_total_tokens: int = 4096,
    max_prefill_tokens: int = 16384,
    max_running_requests: int = 8,
    chunked_prefill_size: int = -1,
    enable_mixed_chunk: bool = False,
    random_seed: int = 0,
    disaggregation_mode: str = "null",
    disaggregation_transfer_backend: str | None = None,
    disaggregation_bootstrap_port: int | None = None,
    num_reserved_decode_tokens: int | None = None,
    allow_prefill_fake_transfer_backend: bool = False,
    disable_radix_cache: bool = False,
) -> Any:
    """Construct an SGLang ``Scheduler`` in this process and return it.

    The caller must have installed the simulated worker
    (``simllm.adapters.sglang.install()``) and set its hooks
    (``configure(step_sink=...)``) first: the scheduler builds its TP worker
    during construction and the hooks are read there.

    The prelude mirrors ``run_scheduler_process`` minus the parts that only
    make sense in a child process: ``publish(server_args, role="scheduler")``
    is required, because ``Scheduler.__init__`` reads the process-global config
    bags rather than ``server_args`` for several fields, including the chunked
    prefill size. ``configure_scheduler_process`` is deliberately not called:
    it installs ``kill_itself_when_parent_died`` and rewrites the process
    title, neither of which belongs in an in-process driver.

    ``disable_overlap_schedule`` is forced on, because the pump unrolls
    ``event_loop_normal`` and the overlap loop has different result semantics.
    Tokenizer initialization is skipped because every request on this narrow
    boundary already carries input token IDs and the simulator never decodes
    text.
    """

    if not isinstance(disaggregation_mode, str):
        raise TypeError("disaggregation_mode must be a string")
    mode = disaggregation_mode.strip().lower()
    if mode not in {"null", "prefill", "decode"}:
        raise ValueError(
            f"unsupported disaggregation_mode {disaggregation_mode!r}; "
            "expected 'null', 'prefill', or 'decode'"
        )
    if type(allow_prefill_fake_transfer_backend) is not bool:
        raise TypeError("allow_prefill_fake_transfer_backend must be a boolean")

    from sglang.srt.managers.scheduler import Scheduler, publish
    from sglang.srt.server_args import PortArgs, ServerArgs

    with _offline_environment():
        server_kwargs: dict[str, Any] = {
            "model_path": str(model_path),
            "device": device,
            "dtype": dtype,
            "tp_size": int(tp_size),
            "page_size": int(page_size),
            "context_length": int(context_length),
            "max_total_tokens": int(max_total_tokens),
            "max_prefill_tokens": int(max_prefill_tokens),
            "max_running_requests": int(max_running_requests),
            "chunked_prefill_size": int(chunked_prefill_size),
            "enable_mixed_chunk": bool(enable_mixed_chunk),
            "random_seed": int(random_seed),
            "disable_overlap_schedule": True,
            "disable_cuda_graph": True,
            "skip_tokenizer_init": True,
        }
        if int(ep_size) != 1:
            server_kwargs["ep_size"] = int(ep_size)
        if disable_radix_cache:
            server_kwargs["disable_radix_cache"] = True
        if mode != "null":
            server_kwargs["disaggregation_mode"] = mode
        if disaggregation_transfer_backend is not None:
            server_kwargs["disaggregation_transfer_backend"] = str(
                disaggregation_transfer_backend
            )
        if disaggregation_bootstrap_port is not None:
            server_kwargs["disaggregation_bootstrap_port"] = int(
                disaggregation_bootstrap_port
            )
        if num_reserved_decode_tokens is not None:
            server_kwargs["num_reserved_decode_tokens"] = int(
                num_reserved_decode_tokens
            )
        prefill_fake_ctx = (
            _allow_prefill_fake_transfer_backend()
            if (
                allow_prefill_fake_transfer_backend
                and mode == "prefill"
                and disaggregation_transfer_backend == "fake"
            )
            else contextlib.nullcontext()
        )
        with prefill_fake_ctx:
            server_args = ServerArgs(**server_kwargs)
            resolved_port_args = (
                PortArgs.init_new(server_args) if port_args is None else port_args
            )
            publish(server_args, role="scheduler")
            scheduler = Scheduler(
                server_args=server_args,
                port_args=resolved_port_args,
                gpu_id=0,
                tp_rank=int(tp_rank),
                moe_ep_rank=int(moe_ep_rank),
                pp_rank=0,
                attn_cp_rank=0,
                moe_dp_rank=0,
                dp_rank=None,
            )
    from simllm.adapters.sglang.worker import active_sample_identity

    refusal = chunked_prefill_refusal(
        getattr(scheduler, "chunked_prefill_size", None),
        sample_identity=active_sample_identity(),
    )
    if refusal is not None:
        raise RuntimeError(refusal)
    return scheduler


@dataclass(frozen=True)
class TpRankSnapshot:
    """Observed parallel, worker, and completion state of one live SGLang TP rank."""

    tp_rank: int
    moe_ep_rank: int
    ps_tp_size: int
    ps_attn_tp_size: int
    ps_moe_ep_size: int
    tp_group_world_size: int
    executed_tp_size: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    local_num_experts: int
    step_count: int
    final_clock_ps: int
    emitted_token_ids: tuple[tuple[str, tuple[int, ...]], ...]
    cached_tokens: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class TpStepConsensus:
    """Cross-rank agreement record for one multi-rank SGLang cohort step."""

    step_ordinal: int
    ran_batch: bool
    batch_size: int
    forward_mode: str | None
    scheduled_request_ids: tuple[str, ...]
    output_grew_request_ids: tuple[str, ...]
    clock_now_ps: int
    rank_count: int
    all_ranks_agreed: bool


class _FollowerStepSink:
    """Step sink on follower TP ranks that replays Rank 0's settled StepResult."""

    def __init__(
        self,
        *,
        tp_ranks: tuple[int, ...] | None,
        dims: Any,
        host_model: Any,
    ) -> None:
        self.tp_ranks = tp_ranks
        self.dims = dims
        self.host_model = host_model
        self._armed: deque[tuple[Any, Any]] = deque()

    def arm(self, expected_record: Any, expected_result: Any) -> None:
        self._armed.append((expected_record, expected_result))

    def __call__(self, record: Any) -> Any:
        if not self._armed:
            raise RuntimeError(
                "follower TP rank executed a batch that Rank 0 did not arm"
            )
        expected_record, expected_result = self._armed.popleft()
        if record != expected_record:
            raise RuntimeError(
                f"follower StepRecord {record!r} disagrees with Rank 0 {expected_record!r}"
            )
        return expected_result


def _cleanup_sglang_distributed() -> None:
    """Tear down SGLang's process-global parallel state if initialized."""

    with contextlib.suppress(Exception):
        from sglang.srt.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        destroy_model_parallel()
        destroy_distributed_environment()
    with contextlib.suppress(Exception):
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _snapshot_rank(
    scheduler: Any,
    pump: SglangSchedulerPump,
    worker: Any,
) -> TpRankSnapshot:
    ps = getattr(scheduler, "ps", None)
    tp_group = getattr(scheduler, "tp_group", None)
    world_size = int(
        getattr(tp_group, "world_size", None)
        or getattr(ps, "tp_size", 1)
        or 1
    )
    cached_by_rid: dict[str, int] = {}
    for rec in getattr(worker, "step_records", ()):
        for sreq in rec.scheduled:
            if sreq.request_id not in cached_by_rid:
                cached_by_rid[sreq.request_id] = int(sreq.num_cached_tokens)
            elif sreq.num_cached_tokens > 0:
                cached_by_rid[sreq.request_id] += int(sreq.num_cached_tokens)
    for comp in pump.completions:
        cached_by_rid.setdefault(comp.request_id, int(comp.cached_token_count))
    dims = worker.dims
    return TpRankSnapshot(
        tp_rank=int(getattr(ps, "tp_rank", 0) or 0),
        moe_ep_rank=int(getattr(ps, "moe_ep_rank", 0) or 0),
        ps_tp_size=int(getattr(ps, "tp_size", 1) or 1),
        ps_attn_tp_size=int(getattr(ps, "attn_tp_size", 1) or 1),
        ps_moe_ep_size=int(getattr(ps, "moe_ep_size", 1) or 1),
        tp_group_world_size=world_size,
        executed_tp_size=int(getattr(worker, "executed_tp_size", 1) or 1),
        num_heads=int(dims.num_heads),
        num_kv_heads=int(dims.num_kv_heads),
        intermediate_size=int(dims.intermediate_size),
        local_num_experts=int(dims.local_num_experts),
        step_count=len(getattr(worker, "step_records", ())),
        final_clock_ps=int(worker.clock.now_ps),
        emitted_token_ids=pump.emitted_token_ids,
        cached_tokens=tuple(sorted(cached_by_rid.items())),
    )


def _extract_request_spec(req: Any) -> tuple[str, tuple[int, ...], int, tuple[int, ...] | None, bool]:
    rid = str(getattr(req, "rid", ""))
    tokens = tuple(int(t) for t in getattr(req, "input_ids", ()))
    sp = getattr(req, "sampling_params", None)
    max_new = int(getattr(sp, "max_new_tokens", 1))
    raw_stops = getattr(sp, "stop_token_ids", None)
    stop_ids = None if not raw_stops else tuple(int(t) for t in raw_stops)
    return_logprob = bool(getattr(req, "return_logprob", False))
    return (rid, tokens, max_new, stop_ids, return_logprob)


def _run_tp_follower_process(
    conn: Any,
    payload: dict[str, Any],
) -> None:
    """Child entry point for one follower SGLang Scheduler + SimTpModelWorker rank."""

    scheduler = None
    try:
        import torch

        from simllm.adapters.sglang import install
        from simllm.adapters.sglang.worker import (
            SimWorkerConfig,
            configure,
            latest_worker,
            reset_configuration,
        )

        torch_threads = payload.get("torch_num_threads")
        if torch_threads is not None:
            torch.set_num_threads(int(torch_threads))

        reset_configuration()
        install()
        follower_sink = (
            _FollowerStepSink(
                tp_ranks=payload["declared_tp_ranks"],
                dims=payload["sink_dims"],
                host_model=payload["host_model"],
            )
            if payload["has_step_sink"]
            else None
        )
        follower_cfg = SimWorkerConfig(
            mode=payload["mode"],
            gpu=payload["gpu_key"],
            efficiency=payload["efficiency"],
            host_initiation_ps=payload["host_initiation_ps"],
            token_id=payload["token_id"],
            sample_identity=payload["sample_identity"],
            replay_run_path=payload["replay_run_path"],
            model_dims_override=payload["config_dims_override"],
            require_tp_shard_match=payload["config_require_tp_shard_match"],
        )
        configure(
            step_sink=follower_sink,
            compute_provider=payload["compute_provider"],
            gpu=payload["gpu_spec"],
            host_model=payload["host_model"],
            config=follower_cfg,
            dims=payload["hook_dims"],
        )
        scheduler = build_in_process_scheduler(
            model_path=payload["model_path"],
            device=payload["device"],
            dtype=payload["dtype"],
            tp_size=payload["tp_size"],
            ep_size=payload["ep_size"],
            tp_rank=payload["tp_rank"],
            moe_ep_rank=payload["moe_ep_rank"],
            port_args=payload["port_args"],
            page_size=payload["page_size"],
            context_length=payload["context_length"],
            max_total_tokens=payload["max_total_tokens"],
            max_prefill_tokens=payload["max_prefill_tokens"],
            max_running_requests=payload["max_running_requests"],
            chunked_prefill_size=payload["chunked_prefill_size"],
            enable_mixed_chunk=payload["enable_mixed_chunk"],
            random_seed=payload["random_seed"],
        )
        pump = SglangSchedulerPump(scheduler)
        worker = latest_worker()
        if worker is None:
            raise RuntimeError("follower Scheduler did not construct SimTpModelWorker")
        conn.send(("ready", _snapshot_rank(scheduler, pump, worker)))

        from sglang.srt.utils import broadcast_pyobj

        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "submit":
                specs = broadcast_pyobj(
                    None,
                    scheduler.tp_group.rank,
                    scheduler.tp_cpu_group,
                    src=scheduler.tp_group.ranks[0],
                )
                reqs = [
                    tokenized_generate_request(
                        request_id=rid,
                        input_token_ids=tokens,
                        max_new_tokens=max_new,
                        stop_token_ids=stop_ids,
                        return_logprob=ret_lp,
                    )
                    for rid, tokens, max_new, stop_ids, ret_lp in specs
                ]
                pump.submit(reqs)
                conn.send(("submit_ok", len(reqs)))
            elif cmd == "step":
                _, pre_step_clock_ps, ran_batch0, rec0, res0 = msg
                if pre_step_clock_ps > worker.clock.now_ps:
                    worker.clock.advance_to(pre_step_clock_ps)
                if ran_batch0 and follower_sink is not None:
                    follower_sink.arm(rec0, res0)
                outcome = pump.step()
                if outcome.ran_batch != ran_batch0:
                    raise RuntimeError(
                        f"follower rank {payload['tp_rank']} ran_batch={outcome.ran_batch} "
                        f"disagrees with Rank 0 ran_batch={ran_batch0}"
                    )
                scheduled_rids = (
                    tuple(s.request_id for s in worker.step_records[-1].scheduled)
                    if outcome.ran_batch
                    else ()
                )
                conn.send(
                    (
                        "step_ok",
                        (
                            outcome.ran_batch,
                            outcome.batch_size,
                            outcome.forward_mode,
                            scheduled_rids,
                            outcome.output_grew_request_ids,
                            outcome.completions,
                            int(worker.clock.now_ps),
                        ),
                    )
                )
            elif cmd == "snapshot":
                _, target_clock_ps = msg
                if target_clock_ps > worker.clock.now_ps:
                    worker.clock.advance_to(target_clock_ps)
                conn.send(("snapshot_ok", _snapshot_rank(scheduler, pump, worker)))
            elif cmd == "close":
                _, target_clock_ps = msg
                if target_clock_ps > worker.clock.now_ps:
                    worker.clock.advance_to(target_clock_ps)
                snap = _snapshot_rank(scheduler, pump, worker)
                _cleanup_sglang_distributed()
                conn.send(("closed", snap))
                break
            else:
                raise RuntimeError(f"unknown cohort follower command {cmd!r}")
    except BaseException as exc:  # noqa: BLE001 - ship structured traceback across pipe
        import traceback

        with contextlib.suppress(Exception):
            conn.send(("error", f"{type(exc).__name__}: {exc}", traceback.format_exc()))
        _cleanup_sglang_distributed()
    finally:
        with contextlib.suppress(Exception):
            conn.close()


class SglangTpCohortPump:
    """Drive a live ``tp_size``-rank SGLang ``Scheduler`` + ``SimTpModelWorker`` cohort.

    When ``tp_size == 1``, Rank 0 runs directly in the calling process with zero
    child processes, preserving single-rank behavior and artifacts byte for byte.
    When ``tp_size > 1``, Rank 0 runs in the calling process (retaining direct
    ownership of ``HtsimStepSink``) while Ranks ``1 .. tp_size - 1`` spawn as
    sibling processes that join the same ``gloo`` ``tp_group`` and
    ``tp_cpu_group`` on ``PortArgs.nccl_port``, receive request admissions via
    SGLang's ``broadcast_pyobj`` over ``tp_cpu_group``, and verify per-step
    batch, token, and virtual-clock consensus at 0 ps skew.
    """

    def __init__(
        self,
        *,
        model_path: str,
        device: str = "cpu",
        dtype: str = "float32",
        tp_size: int = 1,
        ep_size: int = 1,
        page_size: int = 1,
        context_length: int = 512,
        max_total_tokens: int = 4096,
        max_prefill_tokens: int = 16384,
        max_running_requests: int = 8,
        chunked_prefill_size: int = -1,
        enable_mixed_chunk: bool = False,
        random_seed: int = 0,
        torch_num_threads: int | None = None,
    ) -> None:
        if isinstance(tp_size, bool) or not isinstance(tp_size, Integral):
            raise TypeError("tp_size must be a positive integer")
        if isinstance(ep_size, bool) or not isinstance(ep_size, Integral):
            raise TypeError("ep_size must be a positive integer")
        tp_w = int(tp_size)
        ep_w = int(ep_size)
        if tp_w <= 0:
            raise ValueError(f"tp_size must be positive, got {tp_w}")
        if ep_w <= 0:
            raise ValueError(f"ep_size must be positive, got {ep_w}")
        if tp_w % ep_w != 0:
            raise ValueError(
                f"SGLang cohort tp_size={tp_w} must be divisible by ep_size={ep_w}"
            )

        self.tp_size = tp_w
        self.ep_size = ep_w
        self._closed = False
        self._followers: list[tuple[int, Any, Any]] = []
        self._final_snapshots: tuple[TpRankSnapshot, ...] | None = None
        self.step_consensus: list[TpStepConsensus] = []

        if tp_w == 1:
            self.scheduler = build_in_process_scheduler(
                model_path=model_path,
                device=device,
                dtype=dtype,
                tp_size=1,
                ep_size=1,
                page_size=page_size,
                context_length=context_length,
                max_total_tokens=max_total_tokens,
                max_prefill_tokens=max_prefill_tokens,
                max_running_requests=max_running_requests,
                chunked_prefill_size=chunked_prefill_size,
                enable_mixed_chunk=enable_mixed_chunk,
                random_seed=random_seed,
            )
            self._pump0 = SglangSchedulerPump(self.scheduler)
            from simllm.adapters.sglang.worker import latest_worker

            worker0 = latest_worker()
            if worker0 is None:
                raise RuntimeError("Rank 0 Scheduler did not construct SimTpModelWorker")
            self.worker = worker0
            return

        from sglang.srt.server_args import PortArgs, ServerArgs

        from simllm.adapters.sglang.worker import (
            _HOOKS,
            SimWorkerConfig,
            latest_worker,
        )

        server_kwargs: dict[str, Any] = {
            "model_path": str(model_path),
            "device": device,
            "dtype": dtype,
            "tp_size": tp_w,
            "page_size": int(page_size),
            "context_length": int(context_length),
            "max_total_tokens": int(max_total_tokens),
            "max_prefill_tokens": int(max_prefill_tokens),
            "max_running_requests": int(max_running_requests),
            "chunked_prefill_size": int(chunked_prefill_size),
            "enable_mixed_chunk": bool(enable_mixed_chunk),
            "random_seed": int(random_seed),
            "disable_overlap_schedule": True,
            "disable_cuda_graph": True,
            "skip_tokenizer_init": True,
        }
        if ep_w != 1:
            server_kwargs["ep_size"] = ep_w
        with _offline_environment():
            probe_args = ServerArgs(**server_kwargs)
            shared_port_args = PortArgs.init_new(probe_args)

        cfg0 = _HOOKS.config or SimWorkerConfig.from_env()
        sink0 = _HOOKS.step_sink
        declared_tp_ranks = None
        sink_dims = None
        if sink0 is not None:
            raw_ranks = getattr(sink0, "tp_ranks", None)
            if raw_ranks is None:
                raw_ranks = getattr(getattr(sink0, "config", None), "tp_ranks", None)
            if raw_ranks is not None:
                declared_tp_ranks = tuple(int(r) for r in raw_ranks)
            raw_dims = getattr(sink0, "dims", None)
            if raw_dims is None:
                raw_dims = getattr(getattr(sink0, "config", None), "dims", None)
            sink_dims = raw_dims

        ctx = multiprocessing.get_context("spawn")
        try:
            for rank in range(1, tp_w):
                parent_conn, child_conn = ctx.Pipe(duplex=True)
                moe_ep_rank = (rank % ep_w) if ep_w > 1 else 0
                payload = {
                    "model_path": str(model_path),
                    "device": device,
                    "dtype": dtype,
                    "tp_size": tp_w,
                    "ep_size": ep_w,
                    "tp_rank": rank,
                    "moe_ep_rank": moe_ep_rank,
                    "port_args": shared_port_args,
                    "page_size": int(page_size),
                    "context_length": int(context_length),
                    "max_total_tokens": int(max_total_tokens),
                    "max_prefill_tokens": int(max_prefill_tokens),
                    "max_running_requests": int(max_running_requests),
                    "chunked_prefill_size": int(chunked_prefill_size),
                    "enable_mixed_chunk": bool(enable_mixed_chunk),
                    "random_seed": int(random_seed),
                    "torch_num_threads": torch_num_threads,
                    "has_step_sink": sink0 is not None,
                    "declared_tp_ranks": declared_tp_ranks,
                    "sink_dims": sink_dims,
                    "compute_provider": _HOOKS.compute_provider,
                    "gpu_spec": _HOOKS.gpu,
                    "host_model": _HOOKS.host_model,
                    "hook_dims": _HOOKS.dims,
                    "mode": cfg0.mode,
                    "gpu_key": cfg0.gpu,
                    "efficiency": cfg0.efficiency,
                    "host_initiation_ps": cfg0.host_initiation_ps,
                    "token_id": cfg0.token_id,
                    "sample_identity": cfg0.sample_identity,
                    "replay_run_path": cfg0.replay_run_path,
                    "config_dims_override": cfg0.model_dims_override,
                    "config_require_tp_shard_match": cfg0.require_tp_shard_match,
                }
                proc = ctx.Process(
                    target=_run_tp_follower_process,
                    args=(child_conn, payload),
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._followers.append((rank, proc, parent_conn))

            self.scheduler = build_in_process_scheduler(
                model_path=model_path,
                device=device,
                dtype=dtype,
                tp_size=tp_w,
                ep_size=ep_w,
                tp_rank=0,
                moe_ep_rank=0,
                port_args=shared_port_args,
                page_size=page_size,
                context_length=context_length,
                max_total_tokens=max_total_tokens,
                max_prefill_tokens=max_prefill_tokens,
                max_running_requests=max_running_requests,
                chunked_prefill_size=chunked_prefill_size,
                enable_mixed_chunk=enable_mixed_chunk,
                random_seed=random_seed,
            )
            self._pump0 = SglangSchedulerPump(self.scheduler)
            worker0 = latest_worker()
            if worker0 is None:
                raise RuntimeError("Rank 0 Scheduler did not construct SimTpModelWorker")
            self.worker = worker0

            for rank, _proc, conn in self._followers:
                reply = self._recv_follower(rank, conn)
                if reply[0] != "ready":
                    raise RuntimeError(
                        f"follower rank {rank} returned unexpected handshake {reply!r}"
                    )
        except BaseException:
            self._abort_followers()
            _cleanup_sglang_distributed()
            raise

    def _recv_follower(self, rank: int, conn: Any) -> Any:
        if not conn.poll(300.0):
            raise TimeoutError(f"SGLang TP cohort follower rank {rank} timed out")
        reply = conn.recv()
        if isinstance(reply, tuple) and reply and reply[0] == "error":
            raise RuntimeError(
                f"SGLang TP cohort follower rank {rank} failed: {reply[1]}\n{reply[2]}"
            )
        return reply

    def _abort_followers(self) -> None:
        for _rank, proc, conn in self._followers:
            with contextlib.suppress(Exception):
                conn.close()
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5.0)
        self._followers.clear()

    @property
    def step_ordinal(self) -> int:
        return self._pump0.step_ordinal

    @property
    def completions(self) -> list[PumpCompletion]:
        return self._pump0.completions

    @property
    def submitted_request_ids(self) -> tuple[str, ...]:
        return self._pump0.submitted_request_ids

    @property
    def finished_request_ids(self) -> tuple[str, ...]:
        return self._pump0.finished_request_ids

    @property
    def has_unfinished_requests(self) -> bool:
        return self._pump0.has_unfinished_requests

    @property
    def emitted_token_ids(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return self._pump0.emitted_token_ids

    def output_token_ids(self, request_id: str) -> tuple[int, ...]:
        return self._pump0.output_token_ids(request_id)

    def submit(self, requests: Sequence[Any]) -> None:
        rows = list(requests)
        if not rows:
            return
        if self.tp_size == 1:
            self._pump0.submit(rows)
            return

        from sglang.srt.utils import broadcast_pyobj

        specs = [_extract_request_spec(req) for req in rows]
        for _rank, _proc, conn in self._followers:
            conn.send(("submit",))
        broadcast_pyobj(
            specs,
            self.scheduler.tp_group.rank,
            self.scheduler.tp_cpu_group,
            src=self.scheduler.tp_group.ranks[0],
        )
        self._pump0.submit(rows)
        for rank, _proc, conn in self._followers:
            reply = self._recv_follower(rank, conn)
            if reply != ("submit_ok", len(rows)):
                raise RuntimeError(
                    f"follower rank {rank} submit count mismatch: {reply!r}"
                )

    def step(self) -> PumpStepOutcome:
        if self.tp_size == 1:
            return self._pump0.step()

        pre_step_clock_ps = int(self.worker.clock.now_ps)
        outcome0 = self._pump0.step()
        rec0 = self.worker.step_records[-1] if outcome0.ran_batch else None
        res0 = self.worker.step_results[-1] if outcome0.ran_batch else None
        scheduled0 = (
            tuple(s.request_id for s in rec0.scheduled) if rec0 is not None else ()
        )
        clock0 = int(self.worker.clock.now_ps)

        for _rank, _proc, conn in self._followers:
            conn.send(("step", pre_step_clock_ps, outcome0.ran_batch, rec0, res0))

        agreed = True
        for rank, _proc, conn in self._followers:
            reply = self._recv_follower(rank, conn)
            if reply[0] != "step_ok":
                raise RuntimeError(f"follower rank {rank} unexpected step reply {reply!r}")
            (
                ran_r,
                bsize_r,
                fmode_r,
                sched_r,
                grew_r,
                comp_r,
                clock_r,
            ) = reply[1]
            if (
                ran_r != outcome0.ran_batch
                or bsize_r != outcome0.batch_size
                or fmode_r != outcome0.forward_mode
                or sched_r != scheduled0
                or grew_r != outcome0.output_grew_request_ids
                or comp_r != outcome0.completions
                or clock_r != clock0
            ):
                agreed = False
                raise RuntimeError(
                    f"SGLang TP cohort rank {rank} diverged from Rank 0 on step "
                    f"{outcome0.step_ordinal}: rank={reply[1]!r} vs "
                    f"rank0={(outcome0.ran_batch, outcome0.batch_size, outcome0.forward_mode, scheduled0, outcome0.output_grew_request_ids, outcome0.completions, clock0)!r}"
                )

        self.step_consensus.append(
            TpStepConsensus(
                step_ordinal=outcome0.step_ordinal,
                ran_batch=outcome0.ran_batch,
                batch_size=outcome0.batch_size,
                forward_mode=outcome0.forward_mode,
                scheduled_request_ids=scheduled0,
                output_grew_request_ids=outcome0.output_grew_request_ids,
                clock_now_ps=clock0,
                rank_count=self.tp_size,
                all_ranks_agreed=agreed,
            )
        )
        return outcome0

    def rank_snapshots(self) -> tuple[TpRankSnapshot, ...]:
        if self._final_snapshots is not None:
            return self._final_snapshots
        snap0 = _snapshot_rank(self.scheduler, self._pump0, self.worker)
        if self.tp_size == 1:
            return (snap0,)
        target_clock_ps = int(self.worker.clock.now_ps)
        snaps = [snap0]
        for _rank, _proc, conn in self._followers:
            conn.send(("snapshot", target_clock_ps))
        for rank, _proc, conn in self._followers:
            reply = self._recv_follower(rank, conn)
            if reply[0] != "snapshot_ok":
                raise RuntimeError(f"follower rank {rank} snapshot failed: {reply!r}")
            snaps.append(reply[1])
        return tuple(snaps)

    def close(self) -> tuple[TpRankSnapshot, ...]:
        if self._closed:
            return self._final_snapshots or ()
        self._closed = True
        snap0 = _snapshot_rank(self.scheduler, self._pump0, self.worker)
        snaps = [snap0]
        if self.tp_size > 1:
            target_clock_ps = int(self.worker.clock.now_ps)
            try:
                for _rank, _proc, conn in self._followers:
                    conn.send(("close", target_clock_ps))
                for rank, proc, conn in self._followers:
                    reply = self._recv_follower(rank, conn)
                    if reply[0] != "closed":
                        raise RuntimeError(
                            f"follower rank {rank} close failed: {reply!r}"
                        )
                    snaps.append(reply[1])
                    conn.close()
                    proc.join(timeout=15.0)
            finally:
                self._abort_followers()
                _cleanup_sglang_distributed()
        self._final_snapshots = tuple(snaps)
        return self._final_snapshots

    def __enter__(self) -> SglangTpCohortPump:  # noqa: PYI034 (typing.Self needs 3.11)
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if exc_type is not None:
            with contextlib.suppress(Exception):
                self.close()
            return
        self.close()
