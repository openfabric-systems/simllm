"""Online stateful co-simulator framed protocol, client, and stream server (BRIDGE-2).

Implements ``simllm-cosim-session-v1`` using 4-byte big-endian length-prefixed
canonical UTF-8 JSON frames (maximum 1 MiB). The core protocol owns framing,
handshake, contiguous step sequence checks, incremental ``BookkeepingEntry``
cursor validation, ``CompletionEvent`` projection checks, atomic
``simllm-run-provenance-v2`` before ``simllm-step-result-v3`` verification, and
separate reporting of logical step completion versus physical quiescence.
"""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, BinaryIO, Protocol

from simllm.core.authority import (
    check_bookkeeping_projection,
    check_completion_event_projection,
)
from simllm.core.bookkeeping import (
    BookkeepingEntry,
    BookkeepingLedger,
    RequestBookkeeper,
    validate_bookkeeping_ledger,
)
from simllm.core.bookkeeping_io import (
    bookkeeping_ledger_from_json,
    bookkeeping_ledger_to_json,
)
from simllm.core.execution import (
    CompletionEvent,
    ExecutionGraph,
    ExecutionResult,
)
from simllm.core.execution_io import (
    completion_event_from_json,
    completion_event_to_json,
    execution_graph_from_json,
    execution_graph_to_json,
    execution_result_from_json,
    execution_result_to_json,
    validate_execution_graph,
)
from simllm.core.precision import (
    RunProvenanceV2,
    run_provenance_v2_sha256,
    run_provenance_v2_to_bytes,
    verify_canonical_run_provenance_v2_bytes,
)
from simllm.core.runtime import RuntimeReport
from simllm.core.step import (
    RESULT_SCHEMA,
    RESULT_V3_SCHEMA,
    StepRecord,
    StepResult,
    step_record_from_json,
    step_record_to_json,
)
from simllm.core.step_io import (
    decode_provenance_step_transaction,
    step_result_from_json,
    step_result_to_json,
    step_result_v3_to_bytes,
    step_result_v3_to_json,
)

COSIM_SESSION_SCHEMA = "simllm-cosim-session-v1"
COSIM_MAX_FRAME_BYTES = 1024 * 1024
COSIM_RESULT_MODES = ("compatibility-v2", "compact-device-v3")


class CosimSessionError(ValueError):
    """Protocol, cursor, identity, provenance, or framing failure."""


def _require_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise CosimSessionError(f"{name} must be a boolean")
    return value


def _require_uint(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise CosimSessionError(f"{name} must be an integer >= {minimum}")
    return value


def _require_str(value: object, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise CosimSessionError(f"{name} must be a nonblank string")
    return value


def canonical_cosim_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize one frame body in canonical compact sorted-key UTF-8 JSON."""

    if not isinstance(payload, Mapping):
        raise CosimSessionError("frame payload must be a JSON object")
    try:
        body = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CosimSessionError(f"non-serializable frame payload: {exc}") from exc
    if not (0 < len(body) <= COSIM_MAX_FRAME_BYTES):
        raise CosimSessionError(
            f"frame body size {len(body)} outside (0, {COSIM_MAX_FRAME_BYTES}]"
        )
    return body


def encode_cosim_frame(payload: Mapping[str, Any]) -> bytes:
    """Return length-prefixed canonical JSON frame bytes."""

    body = canonical_cosim_json_bytes(payload)
    return struct.pack(">I", len(body)) + body


def decode_cosim_frame_body(body: bytes) -> dict[str, Any]:
    """Decode and enforce canonical byte identity on one frame body."""

    if not isinstance(body, (bytes, bytearray)):
        raise CosimSessionError("frame body must be bytes")
    raw = bytes(body)
    if not (0 < len(raw) <= COSIM_MAX_FRAME_BYTES):
        raise CosimSessionError(
            f"frame body size {len(raw)} outside (0, {COSIM_MAX_FRAME_BYTES}]"
        )
    try:
        parsed = json.loads(
            raw.decode("utf-8"),
            parse_constant=lambda token: (_ for _ in ()).throw(
                CosimSessionError(f"forbidden JSON constant {token!r}")
            ),
        )
    except UnicodeDecodeError as exc:
        raise CosimSessionError("frame body is not valid UTF-8") from exc
    except json.JSONDecodeError as exc:
        raise CosimSessionError(f"frame body is not valid JSON: {exc}") from exc
    if type(parsed) is not dict:
        raise CosimSessionError("frame root must be a JSON object")
    if canonical_cosim_json_bytes(parsed) != raw:
        raise CosimSessionError("frame body violates canonical sorted-key JSON encoding")
    if parsed.get("schema") != COSIM_SESSION_SCHEMA:
        raise CosimSessionError(
            f"unexpected frame schema {parsed.get('schema')!r}; "
            f"expected {COSIM_SESSION_SCHEMA!r}"
        )
    return parsed


def read_cosim_frame(stream: BinaryIO) -> tuple[dict[str, Any], bytes] | None:
    """Read one length-prefixed frame, returning None on clean EOF at boundary."""

    header = _read_exact(stream, 4, allow_clean_eof=True)
    if header is None:
        return None
    (size,) = struct.unpack(">I", header)
    if not (0 < size <= COSIM_MAX_FRAME_BYTES):
        raise CosimSessionError(
            f"declared frame length {size} outside (0, {COSIM_MAX_FRAME_BYTES}]"
        )
    body = _read_exact(stream, size, allow_clean_eof=False)
    assert body is not None
    parsed = decode_cosim_frame_body(body)
    return parsed, header + body


def _read_exact(
    stream: BinaryIO,
    count: int,
    *,
    allow_clean_eof: bool,
) -> bytes | None:
    chunks = bytearray()
    while len(chunks) < count:
        piece = stream.read(count - len(chunks))
        if not piece:
            if allow_clean_eof and not chunks:
                return None
            raise CosimSessionError("truncated length-prefixed cosim frame")
        chunks.extend(piece)
    return bytes(chunks)


def _entries_from_ledger_tail(
    ledger: BookkeepingLedger,
    start_cursor: int,
) -> list[dict[str, Any]]:
    return bookkeeping_ledger_to_json(ledger)["entries"][start_cursor:]


def _append_entries_to_ledger(
    prior: BookkeepingLedger,
    raw_entries: Sequence[Mapping[str, Any]],
    *,
    expected_start_cursor: int,
) -> tuple[BookkeepingLedger, tuple[BookkeepingEntry, ...]]:
    if len(prior.entries) != expected_start_cursor:
        raise CosimSessionError(
            f"local ledger length {len(prior.entries)} disagrees with "
            f"starting_cursor {expected_start_cursor}"
        )
    for idx, item in enumerate(raw_entries):
        if type(item) is not dict or set(item) != {"sequence", "fact"}:
            raise CosimSessionError("malformed bookkeeping entry in step_events")
        expected_seq = expected_start_cursor + idx
        if item["sequence"] != expected_seq:
            raise CosimSessionError(
                f"non-contiguous bookkeeping entry sequence {item['sequence']}; "
                f"expected {expected_seq}"
            )
    combined_json = bookkeeping_ledger_to_json(prior)
    combined_json["entries"].extend(raw_entries)
    try:
        updated = bookkeeping_ledger_from_json(combined_json)
    except (TypeError, ValueError) as exc:
        raise CosimSessionError(f"invalid incremental bookkeeping batch: {exc}") from exc
    validate_bookkeeping_ledger(updated)
    appended = updated.entries[expected_start_cursor:]
    return updated, appended


@dataclass(frozen=True)
class CosimBackendExecution:
    """Authoritative single-step outcome returned by a retained backend session."""

    execution_result: ExecutionResult
    runtime_report: RuntimeReport
    step_result: StepResult
    quiescent: bool
    quiesced_at_ps: int | None
    pending_native_sequences: tuple[int, ...]
    authority_counters: Mapping[str, int]
    provenance: RunProvenanceV2 | None = None


@dataclass(frozen=True)
class CosimQuiesceResult:
    """Explicit physical quiescence observation on the retained backend."""

    quiescent: bool
    quiesced_at_ps: int
    last_accepted_native_sequence: int
    authority_counters: Mapping[str, int]


class CosimBackendSession(Protocol):
    """Retained backend authority driven by :class:`CosimSessionServer`."""

    @property
    def session_id(self) -> str: ...

    @property
    def backend_authority(self) -> str: ...

    @property
    def effective_hardware_sha256(self) -> str: ...

    @property
    def result_mode(self) -> str: ...

    def execute_step(
        self,
        *,
        sequence: int,
        record: StepRecord,
        graph: ExecutionGraph,
        bookkeeper: RequestBookkeeper,
        await_step_quiescence: bool,
        background_flows: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[CosimBackendExecution, RequestBookkeeper]: ...

    def quiesce(self) -> CosimQuiesceResult: ...

    def close(self) -> CosimQuiesceResult: ...

    def abort(self) -> None: ...


@dataclass(frozen=True)
class CosimSessionOpenAck:
    session_id: str
    backend_authority: str
    effective_hardware_sha256: str
    result_mode: str
    ledger_cursor: int


@dataclass(frozen=True)
class CosimStepOutcome:
    sequence: int
    record: StepRecord
    graph: ExecutionGraph
    completion_events: tuple[CompletionEvent, ...]
    appended_bookkeeping: tuple[BookkeepingEntry, ...]
    execution_result: ExecutionResult
    step_result: StepResult
    provenance: RunProvenanceV2 | None
    starting_cursor: int
    ending_cursor: int
    quiescent: bool
    quiesced_at_ps: int | None
    pending_native_sequences: tuple[int, ...]
    authority_counters: Mapping[str, int]


class CosimSessionServer:
    """Stateful ``simllm-cosim-session-v1`` server over one retained backend."""

    def __init__(self, backend: CosimBackendSession) -> None:
        if backend.result_mode not in COSIM_RESULT_MODES:
            raise CosimSessionError(f"unsupported result_mode {backend.result_mode!r}")
        self._backend = backend
        self._opened = False
        self._closed = False
        self._next_sequence = 1
        self._last_completed_at_ps: int | None = None
        self._last_step_index: int | None = None
        self._bookkeeper = RequestBookkeeper()
        self.transcript: list[tuple[str, bytes]] = []

    @property
    def ledger_cursor(self) -> int:
        return len(self._bookkeeper.snapshot().entries)

    @property
    def ledger(self) -> BookkeepingLedger:
        return self._bookkeeper.snapshot()

    def handle_request(self, request: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Process one decoded request frame and return ordered response frames."""

        if self._closed:
            return [self._error("session_closed", "cosim session is already closed")]
        if request.get("schema") != COSIM_SESSION_SCHEMA:
            return [self._error("bad_schema", "frame schema must be simllm-cosim-session-v1")]
        verb = request.get("verb")
        try:
            if verb == "open":
                return self._handle_open(request)
            if not self._opened:
                raise CosimSessionError("handshake open frame is required before step verbs")
            if verb == "execute_step":
                return self._handle_execute_step(request)
            if verb == "quiesce":
                return self._handle_quiesce(request)
            if verb == "close":
                return self._handle_close(request)
            raise CosimSessionError(f"unsupported cosim verb {verb!r}")
        except CosimSessionError as exc:
            return [self._error("protocol_error", str(exc))]
        except Exception as exc:  # noqa: BLE001 - propagate backend failure over framed stream
            self._closed = True
            self._backend.abort()
            return [self._error("backend_failure", str(exc))]

    def serve_streams(self, reader: BinaryIO, writer: BinaryIO) -> None:
        """Serve length-prefixed frames from ``reader`` to ``writer`` until EOF/close."""

        while True:
            try:
                item = read_cosim_frame(reader)
            except CosimSessionError as exc:
                err_raw = encode_cosim_frame(self._error("framing_error", str(exc)))
                self.transcript.append(("tx", err_raw))
                writer.write(err_raw)
                writer.flush()
                self._closed = True
                self._backend.abort()
                return
            if item is None:
                if not self._closed:
                    self._backend.abort()
                    self._closed = True
                return
            request, raw_in = item
            self.transcript.append(("rx", raw_in))
            responses = self.handle_request(request)
            for resp in responses:
                raw_out = encode_cosim_frame(resp)
                self.transcript.append(("tx", raw_out))
                writer.write(raw_out)
            writer.flush()
            if self._closed:
                return

    def _error(self, code: str, message: str) -> dict[str, Any]:
        return {
            "schema": COSIM_SESSION_SCHEMA,
            "kind": "error",
            "status": "error",
            "code": code,
            "message": message,
            "ledger_cursor": self.ledger_cursor,
            "expected_sequence": self._next_sequence,
        }

    def _handle_open(self, request: Mapping[str, Any]) -> list[dict[str, Any]]:
        if self._opened:
            raise CosimSessionError("duplicate open handshake on active cosim session")
        expected_keys = {"schema", "verb", "session_id", "expected_result_mode"}
        if set(request) != expected_keys:
            raise CosimSessionError("open request fields disagree with simllm-cosim-session-v1")
        req_id = _require_str(request["session_id"], "open.session_id")
        if req_id != self._backend.session_id:
            raise CosimSessionError(
                f"open.session_id {req_id!r} disagrees with backend {self._backend.session_id!r}"
            )
        mode = _require_str(request["expected_result_mode"], "open.expected_result_mode")
        if mode != self._backend.result_mode:
            raise CosimSessionError(
                f"open.expected_result_mode {mode!r} disagrees with {self._backend.result_mode!r}"
            )
        self._opened = True
        return [
            {
                "schema": COSIM_SESSION_SCHEMA,
                "kind": "open_ack",
                "status": "ok",
                "session_id": self._backend.session_id,
                "backend_authority": self._backend.backend_authority,
                "effective_hardware_sha256": self._backend.effective_hardware_sha256,
                "result_mode": self._backend.result_mode,
                "ledger_cursor": self.ledger_cursor,
            }
        ]

    def _handle_execute_step(self, request: Mapping[str, Any]) -> list[dict[str, Any]]:
        allowed = {
            "schema",
            "verb",
            "sequence",
            "starting_cursor",
            "step_record",
            "execution_graph",
            "await_step_quiescence",
            "background_flows",
        }
        required = allowed - {"background_flows"}
        if not (required <= set(request) <= allowed):
            raise CosimSessionError("execute_step fields disagree with simllm-cosim-session-v1")

        seq = _require_uint(request["sequence"], "execute_step.sequence", minimum=1)
        if seq < self._next_sequence:
            raise CosimSessionError(
                f"duplicate step sequence {seq}; expected {self._next_sequence}"
            )
        if seq > self._next_sequence:
            raise CosimSessionError(
                f"frame sequence gap detected: got {seq}, expected {self._next_sequence}"
            )

        start_cursor = _require_uint(request["starting_cursor"], "execute_step.starting_cursor")
        if start_cursor != self.ledger_cursor:
            raise CosimSessionError(
                f"starting_cursor {start_cursor} disagrees with committed cursor "
                f"{self.ledger_cursor}"
            )
        await_quiescence = _require_bool(
            request["await_step_quiescence"], "execute_step.await_step_quiescence"
        )
        bg_raw = request.get("background_flows", [])
        if type(bg_raw) is not list or any(type(item) is not dict for item in bg_raw):
            raise CosimSessionError("background_flows must be a list of flow objects")

        try:
            record = step_record_from_json(request["step_record"])
            graph = execution_graph_from_json(request["execution_graph"])
            validate_execution_graph(graph)
        except (TypeError, ValueError) as exc:
            raise CosimSessionError(f"invalid step_record or execution_graph: {exc}") from exc

        if graph.step_index != record.step_index:
            raise CosimSessionError(
                f"ExecutionGraph.step_index {graph.step_index} disagrees with "
                f"StepRecord.step_index {record.step_index}"
            )
        if graph.released_at_ps != record.virtual_time_ps:
            raise CosimSessionError(
                f"ExecutionGraph.released_at_ps {graph.released_at_ps} disagrees with "
                f"StepRecord.virtual_time_ps {record.virtual_time_ps}"
            )
        if self._last_step_index is not None and record.step_index <= self._last_step_index:
            raise CosimSessionError(
                f"non-increasing step_index {record.step_index} after {self._last_step_index}"
            )
        if (
            self._last_completed_at_ps is not None
            and graph.released_at_ps < self._last_completed_at_ps
        ):
            raise CosimSessionError(
                f"step release timestamp regression: {graph.released_at_ps} < "
                f"{self._last_completed_at_ps}"
            )

        staged_bookkeeper = RequestBookkeeper(self._bookkeeper.snapshot())
        execution, staged_bookkeeper = self._backend.execute_step(
            sequence=seq,
            record=record,
            graph=graph,
            bookkeeper=staged_bookkeeper,
            await_step_quiescence=await_quiescence,
            background_flows=tuple(bg_raw),
        )
        staged_ledger = staged_bookkeeper.snapshot()
        validate_bookkeeping_ledger(staged_ledger)
        check_completion_event_projection(
            graph,
            execution.execution_result,
            execution.runtime_report,
        )
        check_bookkeeping_projection(
            staged_ledger,
            graph,
            execution.execution_result,
            execution.runtime_report,
        )

        exec_res = execution.execution_result
        step_res = execution.step_result
        if (
            step_res.step_index != record.step_index
            or step_res.completed_at_ps != exec_res.completed_at_ps
            or step_res.step_latency_ps != exec_res.completed_at_ps - graph.released_at_ps
        ):
            raise CosimSessionError("StepResult disagrees with ExecutionResult completion")
        if execution.quiescent:
            if (
                execution.quiesced_at_ps is None
                or execution.quiesced_at_ps < exec_res.completed_at_ps
                or execution.pending_native_sequences
            ):
                raise CosimSessionError("quiescent step has invalid quiesced_at_ps or pending work")
        else:
            if execution.quiesced_at_ps is not None or exec_res.quiesced_at_ps is not None:
                raise CosimSessionError(
                    "unquiesced step must keep quiesced_at_ps null until physical drain"
                )

        end_cursor = len(staged_ledger.entries)
        events_frame = {
            "schema": COSIM_SESSION_SCHEMA,
            "kind": "step_events",
            "status": "ok",
            "sequence": seq,
            "execution_id": graph.execution_id,
            "starting_cursor": start_cursor,
            "ending_cursor": end_cursor,
            "completion_events": [
                completion_event_to_json(ev) for ev in exec_res.events
            ],
            "bookkeeping_append": _entries_from_ledger_tail(staged_ledger, start_cursor),
        }

        frames: list[dict[str, Any]] = [events_frame]
        if self._backend.result_mode == "compact-device-v3":
            if execution.provenance is None:
                raise CosimSessionError("compact-device-v3 mode requires RunProvenanceV2")
            prov_bytes = run_provenance_v2_to_bytes(execution.provenance)
            prov_sha = run_provenance_v2_sha256(execution.provenance)
            verify_canonical_run_provenance_v2_bytes(prov_bytes, prov_sha)
            prov_obj = json.loads(prov_bytes.decode("utf-8"))
            v3_json = step_result_v3_to_json(step_res, provenance_bytes=prov_bytes)
            v3_bytes = step_result_v3_to_bytes(step_res, provenance_bytes=prov_bytes)
            decode_provenance_step_transaction((prov_bytes, v3_bytes))
            frames.append(
                {
                    "schema": COSIM_SESSION_SCHEMA,
                    "kind": "step_provenance",
                    "status": "ok",
                    "sequence": seq,
                    "execution_id": graph.execution_id,
                    "provenance_sha256": prov_sha,
                    "run_provenance": prov_obj,
                }
            )
            serialized_step_result = v3_json
        else:
            if execution.provenance is not None:
                raise CosimSessionError("compatibility-v2 mode must not emit RunProvenanceV2")
            serialized_step_result = step_result_to_json(step_res)

        frames.append(
            {
                "schema": COSIM_SESSION_SCHEMA,
                "kind": "step_terminal",
                "status": "ok",
                "sequence": seq,
                "starting_cursor": start_cursor,
                "ending_cursor": end_cursor,
                "execution_result": execution_result_to_json(exec_res),
                "step_result": serialized_step_result,
                "quiescence": {
                    "quiescent": execution.quiescent,
                    "quiesced_at_ps": execution.quiesced_at_ps,
                    "pending_native_sequences": list(execution.pending_native_sequences),
                },
                "authority_counters": dict(execution.authority_counters),
            }
        )

        # Commit server cursor and sequence ONLY after every output frame validated!
        self._bookkeeper = staged_bookkeeper
        self._next_sequence += 1
        self._last_completed_at_ps = exec_res.completed_at_ps
        self._last_step_index = record.step_index
        return frames

    def _handle_quiesce(self, request: Mapping[str, Any]) -> list[dict[str, Any]]:
        if set(request) != {"schema", "verb", "ledger_cursor"}:
            raise CosimSessionError("quiesce request fields disagree with simllm-cosim-session-v1")
        cursor = _require_uint(request["ledger_cursor"], "quiesce.ledger_cursor")
        if cursor != self.ledger_cursor:
            raise CosimSessionError("quiesce.ledger_cursor disagrees with committed cursor")
        q = self._backend.quiesce()
        if not q.quiescent:
            raise CosimSessionError("backend failed to reach physical quiescence")
        if self._last_completed_at_ps is not None and q.quiesced_at_ps < self._last_completed_at_ps:
            raise CosimSessionError("physical quiescence predates logical step completion")
        return [
            {
                "schema": COSIM_SESSION_SCHEMA,
                "kind": "quiesce_ack",
                "status": "ok",
                "ledger_cursor": self.ledger_cursor,
                "quiescent": True,
                "quiesced_at_ps": q.quiesced_at_ps,
                "last_accepted_native_sequence": q.last_accepted_native_sequence,
                "authority_counters": dict(q.authority_counters),
            }
        ]

    def _handle_close(self, request: Mapping[str, Any]) -> list[dict[str, Any]]:
        if set(request) != {"schema", "verb", "ledger_cursor"}:
            raise CosimSessionError("close request fields disagree with simllm-cosim-session-v1")
        cursor = _require_uint(request["ledger_cursor"], "close.ledger_cursor")
        if cursor != self.ledger_cursor:
            raise CosimSessionError("close.ledger_cursor disagrees with committed cursor")
        q = self._backend.close()
        self._closed = True
        return [
            {
                "schema": COSIM_SESSION_SCHEMA,
                "kind": "close_ack",
                "status": "ok",
                "completed_steps": self._next_sequence - 1,
                "ledger_cursor": self.ledger_cursor,
                "quiescent": q.quiescent,
                "quiesced_at_ps": q.quiesced_at_ps,
                "last_accepted_native_sequence": q.last_accepted_native_sequence,
                "authority_counters": dict(q.authority_counters),
            }
        ]


class CosimSessionClient:
    """Stateful ``simllm-cosim-session-v1`` client over subprocess stdio or streams."""

    def __init__(
        self,
        *,
        session_id: str,
        expected_result_mode: str = "compatibility-v2",
        command: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        server: CosimSessionServer | None = None,
    ) -> None:
        _require_str(session_id, "session_id")
        if expected_result_mode not in COSIM_RESULT_MODES:
            raise CosimSessionError(f"unsupported expected_result_mode {expected_result_mode!r}")
        if (command is None) == (server is None):
            raise ValueError("supply exactly one of subprocess command or in-process server")

        self.session_id = session_id
        self.expected_result_mode = expected_result_mode
        self._command = tuple(command) if command is not None else None
        self._env = dict(os.environ if env is None else env)
        self._server = server
        self._proc: subprocess.Popen[bytes] | None = None
        self._open_ack: CosimSessionOpenAck | None = None
        self._next_sequence = 1
        self._last_completed_at_ps: int | None = None
        self._ledger = BookkeepingLedger(())
        self._closed = False
        self.transcript: list[tuple[str, bytes]] = []

    def __enter__(self) -> CosimSessionClient:  # noqa: PYI034 (Python 3.10 compatibility)
        self.open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is not None:
            self.abort()
        elif not self._closed:
            self.close()

    @property
    def open_ack(self) -> CosimSessionOpenAck | None:
        return self._open_ack

    @property
    def ledger_cursor(self) -> int:
        return len(self._ledger.entries)

    @property
    def ledger(self) -> BookkeepingLedger:
        return self._ledger

    def open(self) -> CosimSessionOpenAck:
        if self._open_ack is not None:
            raise CosimSessionError("cosim client is already open")
        if self._closed:
            raise CosimSessionError("cosim client is closed")
        if self._command is not None:
            self._proc = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=self._env,
            )
        frames = self._round_trip(
            {
                "schema": COSIM_SESSION_SCHEMA,
                "verb": "open",
                "session_id": self.session_id,
                "expected_result_mode": self.expected_result_mode,
            },
            expected_count=1,
        )
        ack = frames[0]
        if ack.get("kind") != "open_ack" or ack.get("status") != "ok":
            raise CosimSessionError(f"handshake failed: {ack.get('message', ack)!r}")
        if (
            ack.get("session_id") != self.session_id
            or ack.get("result_mode") != self.expected_result_mode
            or ack.get("ledger_cursor") != 0
        ):
            raise CosimSessionError("open_ack disagrees with requested session identity")
        self._open_ack = CosimSessionOpenAck(
            session_id=_require_str(ack["session_id"], "open_ack.session_id"),
            backend_authority=_require_str(ack["backend_authority"], "open_ack.backend_authority"),
            effective_hardware_sha256=_require_str(
                ack["effective_hardware_sha256"], "open_ack.effective_hardware_sha256"
            ),
            result_mode=_require_str(ack["result_mode"], "open_ack.result_mode"),
            ledger_cursor=0,
        )
        return self._open_ack

    def execute_step(
        self,
        record: StepRecord,
        graph: ExecutionGraph,
        *,
        await_step_quiescence: bool = True,
        background_flows: Sequence[Mapping[str, Any]] = (),
        sequence_override: int | None = None,
        starting_cursor_override: int | None = None,
    ) -> CosimStepOutcome:
        if self._open_ack is None or self._closed:
            raise CosimSessionError("cosim client must be open before execute_step")

        seq = self._next_sequence if sequence_override is None else sequence_override
        start_cursor = (
            self.ledger_cursor
            if starting_cursor_override is None
            else starting_cursor_override
        )
        request = {
            "schema": COSIM_SESSION_SCHEMA,
            "verb": "execute_step",
            "sequence": seq,
            "starting_cursor": start_cursor,
            "step_record": step_record_to_json(record),
            "execution_graph": execution_graph_to_json(graph),
            "await_step_quiescence": await_step_quiescence,
        }
        if background_flows:
            request["background_flows"] = [dict(item) for item in background_flows]

        expected_frames = 3 if self.expected_result_mode == "compact-device-v3" else 2
        frames = self._round_trip(request, expected_count=expected_frames)
        if len(frames) == 1 and frames[0].get("kind") == "error":
            raise CosimSessionError(
                f"server rejected step ({frames[0].get('code')}): {frames[0].get('message')}"
            )
        if len(frames) != expected_frames:
            raise CosimSessionError(
                f"expected {expected_frames} response frames, got {len(frames)}"
            )

        ev_frame = frames[0]
        if ev_frame.get("kind") != "step_events" or ev_frame.get("sequence") != seq:
            raise CosimSessionError("first step response frame must be matching step_events")
        if ev_frame.get("execution_id") != graph.execution_id:
            raise CosimSessionError("step_events execution_id disagrees with input graph")
        if ev_frame.get("starting_cursor") != self.ledger_cursor:
            raise CosimSessionError("step_events starting_cursor disagrees with client ledger")

        completion_events = tuple(
            completion_event_from_json(raw_ev) for raw_ev in ev_frame["completion_events"]
        )
        staged_ledger, appended = _append_entries_to_ledger(
            self._ledger,
            ev_frame["bookkeeping_append"],
            expected_start_cursor=self.ledger_cursor,
        )
        end_cursor = len(staged_ledger.entries)
        if ev_frame.get("ending_cursor") != end_cursor:
            raise CosimSessionError("step_events ending_cursor disagrees with appended entries")

        provenance: RunProvenanceV2 | None = None
        if self.expected_result_mode == "compact-device-v3":
            prov_frame, term_frame = frames[1], frames[2]
            if prov_frame.get("kind") != "step_provenance" or prov_frame.get("sequence") != seq:
                raise CosimSessionError("compact-device step missing step_provenance before terminal")
            if term_frame.get("kind") != "step_terminal" or term_frame.get("sequence") != seq:
                raise CosimSessionError("compact-device step missing step_terminal")
            prov_bytes = (
                json.dumps(
                    prov_frame["run_provenance"],
                    ensure_ascii=True,
                    allow_nan=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode("utf-8")
            declared_sha = _require_str(
                prov_frame["provenance_sha256"], "step_provenance.provenance_sha256"
            )
            try:
                verify_canonical_run_provenance_v2_bytes(prov_bytes, declared_sha)
            except ValueError as exc:
                raise CosimSessionError(f"provenance-v2 verification failed: {exc}") from exc
            v3_obj = term_frame["step_result"]
            if type(v3_obj) is not dict or v3_obj.get("schema") != RESULT_V3_SCHEMA:
                raise CosimSessionError("compact-device step_terminal must carry simllm-step-result-v3")
            v3_bytes = (
                json.dumps(
                    v3_obj,
                    ensure_ascii=True,
                    allow_nan=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode("utf-8")
            try:
                provenance, step_result = decode_provenance_step_transaction(
                    (prov_bytes, v3_bytes)
                )
            except ValueError as exc:
                raise CosimSessionError(f"provenance-v3 verification failed: {exc}") from exc
        else:
            term_frame = frames[1]
            if term_frame.get("kind") != "step_terminal" or term_frame.get("sequence") != seq:
                raise CosimSessionError("compatibility step missing matching step_terminal")
            v2_obj = term_frame["step_result"]
            if type(v2_obj) is not dict or v2_obj.get("schema") != RESULT_SCHEMA:
                raise CosimSessionError("compatibility step_terminal must carry simllm-step-result-v2")
            step_result = step_result_from_json(v2_obj)

        if (
            term_frame.get("starting_cursor") != self.ledger_cursor
            or term_frame.get("ending_cursor") != end_cursor
        ):
            raise CosimSessionError("step_terminal cursors disagree with step_events")

        execution_result = execution_result_from_json(term_frame["execution_result"])
        if execution_result.execution_id != graph.execution_id:
            raise CosimSessionError("ExecutionResult execution_id disagrees with input graph")
        if execution_result.events != completion_events:
            raise CosimSessionError("step_terminal ExecutionResult events disagree with step_events")
        if (
            step_result.step_index != record.step_index
            or step_result.completed_at_ps != execution_result.completed_at_ps
            or step_result.step_latency_ps != execution_result.completed_at_ps - graph.released_at_ps
        ):
            raise CosimSessionError("step_terminal StepResult disagrees with ExecutionResult")
        if (
            self._last_completed_at_ps is not None
            and step_result.completed_at_ps < self._last_completed_at_ps
        ):
            raise CosimSessionError("published StepResult completion regressed in time")

        q_info = term_frame["quiescence"]
        quiescent = _require_bool(q_info["quiescent"], "quiescence.quiescent")
        q_at = q_info["quiesced_at_ps"]
        if quiescent:
            if type(q_at) is not int or q_at < execution_result.completed_at_ps:
                raise CosimSessionError("quiescent step_terminal has invalid quiesced_at_ps")
        else:
            if q_at is not None or execution_result.quiesced_at_ps is not None:
                raise CosimSessionError("unquiesced step_terminal leaked non-null quiesced_at_ps")
        pending_seqs = tuple(
            _require_uint(x, "pending_native_sequence", minimum=1)
            for x in q_info["pending_native_sequences"]
        )

        # Commit client state ONLY after all identities, cursors, provenance, and quiescence pass!
        prev_cursor = self.ledger_cursor
        self._ledger = staged_ledger
        self._next_sequence = seq + 1
        self._last_completed_at_ps = step_result.completed_at_ps
        return CosimStepOutcome(
            sequence=seq,
            record=record,
            graph=graph,
            completion_events=completion_events,
            appended_bookkeeping=appended,
            execution_result=execution_result,
            step_result=step_result,
            provenance=provenance,
            starting_cursor=prev_cursor,
            ending_cursor=end_cursor,
            quiescent=quiescent,
            quiesced_at_ps=q_at,
            pending_native_sequences=pending_seqs,
            authority_counters=dict(term_frame["authority_counters"]),
        )

    def quiesce(self) -> CosimQuiesceResult:
        if self._open_ack is None or self._closed:
            raise CosimSessionError("cosim client must be open before quiesce")
        frames = self._round_trip(
            {
                "schema": COSIM_SESSION_SCHEMA,
                "verb": "quiesce",
                "ledger_cursor": self.ledger_cursor,
            },
            expected_count=1,
        )
        ack = frames[0]
        if ack.get("kind") != "quiesce_ack" or ack.get("status") != "ok":
            raise CosimSessionError(f"quiesce failed: {ack.get('message', ack)!r}")
        if ack.get("ledger_cursor") != self.ledger_cursor or ack.get("quiescent") is not True:
            raise CosimSessionError("quiesce_ack cursor or quiescence mismatch")
        q_at = _require_uint(ack["quiesced_at_ps"], "quiesce_ack.quiesced_at_ps")
        if self._last_completed_at_ps is not None and q_at < self._last_completed_at_ps:
            raise CosimSessionError("quiesced_at_ps precedes logical completion")
        return CosimQuiesceResult(
            quiescent=True,
            quiesced_at_ps=q_at,
            last_accepted_native_sequence=_require_uint(
                ack["last_accepted_native_sequence"], "last_accepted_native_sequence"
            ),
            authority_counters=dict(ack["authority_counters"]),
        )

    def close(self) -> CosimQuiesceResult:
        if self._closed:
            raise CosimSessionError("cosim client is already closed")
        if self._open_ack is None:
            self._closed = True
            return CosimQuiesceResult(True, 0, 0, {})
        try:
            frames = self._round_trip(
                {
                    "schema": COSIM_SESSION_SCHEMA,
                    "verb": "close",
                    "ledger_cursor": self.ledger_cursor,
                },
                expected_count=1,
            )
            ack = frames[0]
            if ack.get("kind") != "close_ack" or ack.get("status") != "ok":
                raise CosimSessionError(f"close failed: {ack.get('message', ack)!r}")
            if (
                ack.get("ledger_cursor") != self.ledger_cursor
                or ack.get("completed_steps") != self._next_sequence - 1
            ):
                raise CosimSessionError("close_ack cursor or completed_steps mismatch")
            if self._proc is not None:
                rc = self._proc.wait(timeout=15)
                if rc != 0:
                    err_text = (
                        self._proc.stderr.read().decode("utf-8", errors="replace")
                        if self._proc.stderr is not None
                        else ""
                    )
                    raise CosimSessionError(f"cosim server exited with {rc}: {err_text}")
            self._closed = True
            return CosimQuiesceResult(
                quiescent=_require_bool(ack["quiescent"], "close_ack.quiescent"),
                quiesced_at_ps=_require_uint(ack["quiesced_at_ps"], "close_ack.quiesced_at_ps"),
                last_accepted_native_sequence=_require_uint(
                    ack["last_accepted_native_sequence"], "last_accepted_native_sequence"
                ),
                authority_counters=dict(ack["authority_counters"]),
            )
        finally:
            if self._proc is not None and self._proc.poll() is None:
                self.abort()

    def abort(self) -> None:
        self._closed = True
        if self._server is not None:
            self._server._backend.abort()
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(timeout=5)
            for handle in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if handle is not None:
                    handle.close()

    def _round_trip(
        self,
        request: Mapping[str, Any],
        *,
        expected_count: int,
    ) -> list[dict[str, Any]]:
        raw_req = encode_cosim_frame(request)
        self.transcript.append(("tx", raw_req))

        if self._server is not None:
            buf_in = io.BytesIO(raw_req)
            item = read_cosim_frame(buf_in)
            assert item is not None
            decoded_req, _ = item
            raw_resps = self._server.handle_request(decoded_req)
            out: list[dict[str, Any]] = []
            for resp in raw_resps:
                wire = encode_cosim_frame(resp)
                self.transcript.append(("rx", wire))
                parsed, _ = read_cosim_frame(io.BytesIO(wire))
                assert parsed is not None
                out.append(parsed)
            return out

        assert self._proc is not None
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(raw_req)
        self._proc.stdin.flush()

        responses: list[dict[str, Any]] = []
        for _ in range(expected_count):
            item = read_cosim_frame(self._proc.stdout)
            if item is None:
                err_text = (
                    self._proc.stderr.read().decode("utf-8", errors="replace")
                    if self._proc.stderr is not None
                    else ""
                )
                raise CosimSessionError(f"unexpected EOF from cosim server: {err_text}")
            parsed, raw_wire = item
            self.transcript.append(("rx", raw_wire))
            responses.append(parsed)
            if parsed.get("kind") == "error":
                break
        return responses


__all__ = [
    "COSIM_MAX_FRAME_BYTES",
    "COSIM_RESULT_MODES",
    "COSIM_SESSION_SCHEMA",
    "CosimBackendExecution",
    "CosimBackendSession",
    "CosimQuiesceResult",
    "CosimSessionClient",
    "CosimSessionError",
    "CosimSessionOpenAck",
    "CosimSessionServer",
    "CosimStepOutcome",
    "canonical_cosim_json_bytes",
    "decode_cosim_frame_body",
    "encode_cosim_frame",
    "read_cosim_frame",
]
