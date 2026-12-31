"""Strict JSON codec for the complete :class:`StepResult` contract."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from simllm.core._wire import (
    _array,
    _enum_value,
    _fail,
    _fields,
    _integer,
    _object,
    _string,
)
from simllm.core.precision import (
    RUN_PROVENANCE_V2_SCHEMA,
    RunProvenanceV2,
    run_provenance_v2_to_bytes,
    verify_canonical_run_provenance_v2_bytes,
)
from simllm.core.step import (
    LEGACY_RESULT_SCHEMA,
    RESULT_SCHEMA,
    RESULT_V3_SCHEMA,
    AdditiveVisitTotals,
    LatencyAttribution,
    ProvenanceStepResult,
    RequestMetric,
    RequestPhase,
    RunProvenanceRef,
    StepResult,
)

_ATTRIBUTION_FIELDS = (
    "queue_ps",
    "kv_ps",
    "kernel_ps",
    "dma_ps",
    "collective_ps",
    "nic_ps",
    "control_ps",
)
_ADDITIVE_FIELDS = (
    "queue_wait_ps",
    "service_ps",
    "visibility_ps",
    "visit_count",
)
_METRIC_FIELDS = {
    "request_id",
    "phase",
    "token_index",
    "completed_at_ps",
    "latency_ps",
    "ttft_ps",
    "tpot_ps",
    "attribution",
    "additive_visit_totals",
}
_RESULT_FIELDS = {
    "schema",
    "step_index",
    "step_latency_ps",
    "completed_at_ps",
    "request_metrics",
    "additive_visit_totals",
}


def _attribution_to_json(value: LatencyAttribution) -> dict[str, int]:
    if not isinstance(value, LatencyAttribution):
        _fail("result.request_metrics.attribution", "expected LatencyAttribution")
    return {name: cast(int, getattr(value, name)) for name in _ATTRIBUTION_FIELDS}


def _attribution_from_json(value: Any, path: str) -> LatencyAttribution:
    payload = _object(value, path)
    fields = set(_ATTRIBUTION_FIELDS)
    _fields(payload, path, required=fields)
    return LatencyAttribution(
        **{
            name: _integer(payload[name], f"{path}.{name}", nonnegative=True)
            for name in _ATTRIBUTION_FIELDS
        }
    )


def _additive_to_json(value: AdditiveVisitTotals) -> dict[str, int]:
    if not isinstance(value, AdditiveVisitTotals):
        _fail(
            "result.additive_visit_totals",
            "expected AdditiveVisitTotals",
        )
    return {name: cast(int, getattr(value, name)) for name in _ADDITIVE_FIELDS}


def _additive_from_json(value: Any, path: str) -> AdditiveVisitTotals:
    payload = _object(value, path)
    fields = set(_ADDITIVE_FIELDS)
    _fields(payload, path, required=fields)
    return AdditiveVisitTotals(
        **{
            name: _integer(payload[name], f"{path}.{name}", nonnegative=True)
            for name in _ADDITIVE_FIELDS
        }
    )


def _fraction_to_json(value: Fraction | None) -> dict[str, int] | None:
    if value is None:
        return None
    if not isinstance(value, Fraction):
        _fail("result.request_metrics.tpot_ps", "expected Fraction or null")
    if value < 0:
        _fail("result.request_metrics.tpot_ps", "must be nonnegative")
    return {"numerator": value.numerator, "denominator": value.denominator}


def _fraction_from_json(value: Any, path: str) -> Fraction | None:
    if value is None:
        return None
    payload = _object(value, path)
    _fields(payload, path, required={"numerator", "denominator"})
    numerator = _integer(payload["numerator"], f"{path}.numerator", nonnegative=True)
    denominator = _integer(payload["denominator"], f"{path}.denominator", minimum=1)
    if math.gcd(numerator, denominator) != 1:
        _fail(path, "fraction must be reduced")
    if numerator == 0 and denominator != 1:
        _fail(path, "zero must use denominator 1")
    return Fraction(numerator, denominator)


def _metric_to_json(metric: RequestMetric, path: str) -> dict[str, Any]:
    if not isinstance(metric, RequestMetric):
        _fail(path, "expected RequestMetric")
    if not isinstance(metric.phase, RequestPhase):
        _fail(f"{path}.phase", "expected RequestPhase")
    return {
        "request_id": metric.request_id,
        "phase": metric.phase.value,
        "token_index": metric.token_index,
        "completed_at_ps": metric.completed_at_ps,
        "latency_ps": metric.latency_ps,
        "ttft_ps": metric.ttft_ps,
        "tpot_ps": _fraction_to_json(metric.tpot_ps),
        "attribution": _attribution_to_json(metric.attribution),
        "additive_visit_totals": _additive_to_json(
            metric.additive_visit_totals
        ),
    }


def _metric_from_json(value: Any, path: str) -> RequestMetric:
    payload = _object(value, path)
    _fields(payload, path, required=_METRIC_FIELDS)
    return RequestMetric(
        request_id=_string(payload["request_id"], f"{path}.request_id"),
        phase=_enum_value(RequestPhase, payload["phase"], f"{path}.phase"),
        token_index=_integer(payload["token_index"], f"{path}.token_index", minimum=1),
        completed_at_ps=_integer(
            payload["completed_at_ps"],
            f"{path}.completed_at_ps",
            nonnegative=True,
        ),
        latency_ps=_integer(
            payload["latency_ps"], f"{path}.latency_ps", nonnegative=True
        ),
        ttft_ps=_integer(payload["ttft_ps"], f"{path}.ttft_ps", nonnegative=True),
        tpot_ps=_fraction_from_json(payload["tpot_ps"], f"{path}.tpot_ps"),
        attribution=_attribution_from_json(
            payload["attribution"], f"{path}.attribution"
        ),
        additive_visit_totals=_additive_from_json(
            payload["additive_visit_totals"],
            f"{path}.additive_visit_totals",
        ),
    )


def _validate_step_result(result: StepResult) -> None:
    if not isinstance(result, StepResult):
        _fail("result", "expected StepResult")
    for name in ("step_index", "step_latency_ps", "completed_at_ps"):
        _integer(getattr(result, name), f"result.{name}", nonnegative=True)
    if not isinstance(result.request_metrics, tuple):
        _fail("result.request_metrics", "in-memory contract requires a tuple")
    request_ids: list[str] = []
    for index, metric in enumerate(result.request_metrics):
        path = f"result.request_metrics[{index}]"
        _metric_to_json(metric, path)
        if metric.completed_at_ps > result.completed_at_ps:
            _fail(path, "completion exceeds result.completed_at_ps")
        request_ids.append(metric.request_id)
    if len(request_ids) != len(set(request_ids)):
        _fail("result.request_metrics", "contains duplicate request IDs")
    if result.additive_visit_totals is not None:
        _additive_to_json(result.additive_visit_totals)


def step_result_to_json(result: StepResult) -> dict[str, Any]:
    """Return the canonical JSON-ready form of one full step result."""

    _validate_step_result(result)
    if result.run_provenance_ref is not None:
        _fail(
            "result.run_provenance_ref",
            "v2 step_result_to_json forbids run_provenance_ref; "
            "use step_result_v3_to_json with verified v2 provenance",
        )
    return {
        "schema": RESULT_SCHEMA,
        "step_index": result.step_index,
        "step_latency_ps": result.step_latency_ps,
        "completed_at_ps": result.completed_at_ps,
        "request_metrics": [
            _metric_to_json(metric, f"result.request_metrics[{index}]")
            for index, metric in enumerate(result.request_metrics)
        ],
        "additive_visit_totals": (
            None
            if result.additive_visit_totals is None
            else _additive_to_json(result.additive_visit_totals)
        ),
    }


def step_result_from_json(value: Any) -> StepResult:
    """Parse and validate one canonical full step-result payload."""

    payload = _object(value, "result")
    if "schema" not in payload:
        _fail("result", "missing fields ['schema']")
    schema = _string(payload["schema"], "result.schema")
    if schema == LEGACY_RESULT_SCHEMA:
        _fail(
            "result.schema",
            "unsupported legacy schema 'atlahs-closed-loop-result-v1'; "
            "no accepted legacy payload exists to upgrade",
        )
    if schema != RESULT_SCHEMA:
        _fail(
            "result.schema",
            f"unsupported schema {schema!r}; expected {RESULT_SCHEMA!r}",
        )
    _fields(payload, "result", required=_RESULT_FIELDS)
    metrics = tuple(
        _metric_from_json(entry, f"result.request_metrics[{index}]")
        for index, entry in enumerate(
            _array(payload["request_metrics"], "result.request_metrics")
        )
    )
    additive_value = payload["additive_visit_totals"]
    additive = (
        None
        if additive_value is None
        else _additive_from_json(additive_value, "result.additive_visit_totals")
    )
    result = StepResult(
        step_index=_integer(
            payload["step_index"], "result.step_index", nonnegative=True
        ),
        step_latency_ps=_integer(
            payload["step_latency_ps"],
            "result.step_latency_ps",
            nonnegative=True,
        ),
        completed_at_ps=_integer(
            payload["completed_at_ps"],
            "result.completed_at_ps",
            nonnegative=True,
        ),
        request_metrics=metrics,
        additive_visit_totals=additive,
    )
    _validate_step_result(result)
    return result


class StepResultStream:
    """Append step results to a JSONL path the moment each step completes.

    This is the companion of :class:`~simllm.core.step.StepRecordStream`. A
    producer appends a step's record first and its result second, so a reader
    that has taken ``n`` results finds the ``n`` records they belong to. The
    file is emptied when the stream is created and not at the first append:
    a reader in another process may look before the first step completes, and it
    must not take the results of an earlier run for this one's.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text("", encoding="utf-8")

    @property
    def path(self) -> Path:
        return self._path

    def append(self, result: StepResult) -> None:
        line = json.dumps(step_result_to_json(result)) + "\n"
        with open(self._path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)


def step_results_from_jsonl(path: str | Path) -> list[StepResult]:
    """Load a newline-delimited step-result dump.

    Every non-blank line must be one schema-tagged result; a bad line names its
    line number.
    """

    results: list[StepResult] = []
    with open(Path(path), encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                results.append(step_result_from_json(json.loads(line)))
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return results


_RESULT_V3_FIELDS = _RESULT_FIELDS | {"run_provenance_ref"}


def _resolve_provenance_bytes(
    *,
    provenance: RunProvenanceV2 | None = None,
    provenance_bytes: bytes | None = None,
    provenance_path: str | Path | None = None,
) -> bytes:
    supplied = [
        item is not None for item in (provenance, provenance_bytes, provenance_path)
    ]
    if sum(supplied) != 1:
        _fail(
            "result.run_provenance_ref",
            "supply exact one canonical v2 provenance source "
            "(provenance, provenance_bytes, or provenance_path)",
        )
    if provenance is not None:
        if not isinstance(provenance, RunProvenanceV2):
            _fail("provenance", "expected RunProvenanceV2")
        return run_provenance_v2_to_bytes(provenance)
    if provenance_bytes is not None:
        if not isinstance(provenance_bytes, bytes):
            _fail("provenance_bytes", "expected bytes")
        return provenance_bytes
    assert provenance_path is not None
    target = Path(provenance_path)
    if not target.is_file():
        _fail("provenance_path", "referenced provenance record is missing")
    return target.read_bytes()


def step_result_v3_to_json(
    result: StepResult,
    *,
    provenance: RunProvenanceV2 | None = None,
    provenance_bytes: bytes | None = None,
    provenance_path: str | Path | None = None,
) -> dict[str, Any]:
    """Serialize one strict v3 step result after verifying its v2 provenance ref."""

    _validate_step_result(result)
    ref = result.run_provenance_ref
    if ref is None or not isinstance(ref, RunProvenanceRef):
        _fail(
            "result.run_provenance_ref",
            "simllm-step-result-v3 requires a verified RunProvenanceRef",
        )
    ref.__post_init__()
    raw_prov = _resolve_provenance_bytes(
        provenance=provenance,
        provenance_bytes=provenance_bytes,
        provenance_path=provenance_path,
    )
    verify_canonical_run_provenance_v2_bytes(raw_prov, ref.sha256)
    return {
        "schema": RESULT_V3_SCHEMA,
        "step_index": result.step_index,
        "step_latency_ps": result.step_latency_ps,
        "completed_at_ps": result.completed_at_ps,
        "request_metrics": [
            _metric_to_json(metric, f"result.request_metrics[{index}]")
            for index, metric in enumerate(result.request_metrics)
        ],
        "additive_visit_totals": (
            None
            if result.additive_visit_totals is None
            else _additive_to_json(result.additive_visit_totals)
        ),
        "run_provenance_ref": {
            "schema": RUN_PROVENANCE_V2_SCHEMA,
            "sha256": ref.sha256,
        },
    }


def step_result_v3_from_json(
    value: Any,
    *,
    provenance: RunProvenanceV2 | None = None,
    provenance_bytes: bytes | None = None,
    provenance_path: str | Path | None = None,
) -> StepResult:
    """Parse one strict v3 step result and verify its canonical v2 provenance."""

    payload = _object(value, "result")
    if "schema" not in payload:
        _fail("result", "missing fields ['schema']")
    schema = _string(payload["schema"], "result.schema")
    if schema != RESULT_V3_SCHEMA:
        _fail(
            "result.schema",
            f"unsupported schema {schema!r}; expected {RESULT_V3_SCHEMA!r}",
        )
    _fields(payload, "result", required=_RESULT_V3_FIELDS)
    ref_payload = _object(
        payload["run_provenance_ref"],
        "result.run_provenance_ref",
    )
    _fields(
        ref_payload,
        "result.run_provenance_ref",
        required={"schema", "sha256"},
    )
    ref = RunProvenanceRef(
        schema=_string(ref_payload["schema"], "result.run_provenance_ref.schema"),
        sha256=_string(ref_payload["sha256"], "result.run_provenance_ref.sha256"),
    )
    raw_prov = _resolve_provenance_bytes(
        provenance=provenance,
        provenance_bytes=provenance_bytes,
        provenance_path=provenance_path,
    )
    verify_canonical_run_provenance_v2_bytes(raw_prov, ref.sha256)

    metrics = tuple(
        _metric_from_json(entry, f"result.request_metrics[{index}]")
        for index, entry in enumerate(
            _array(payload["request_metrics"], "result.request_metrics")
        )
    )
    additive_value = payload["additive_visit_totals"]
    additive = (
        None
        if additive_value is None
        else _additive_from_json(additive_value, "result.additive_visit_totals")
    )
    result = ProvenanceStepResult(
        step_index=_integer(
            payload["step_index"], "result.step_index", nonnegative=True
        ),
        step_latency_ps=_integer(
            payload["step_latency_ps"],
            "result.step_latency_ps",
            nonnegative=True,
        ),
        completed_at_ps=_integer(
            payload["completed_at_ps"],
            "result.completed_at_ps",
            nonnegative=True,
        ),
        request_metrics=metrics,
        additive_visit_totals=additive,
        run_provenance_ref=ref,
    )
    _validate_step_result(result)
    return result


def step_result_v3_to_bytes(
    result: StepResult,
    *,
    provenance: RunProvenanceV2 | None = None,
    provenance_bytes: bytes | None = None,
    provenance_path: str | Path | None = None,
) -> bytes:
    """Return canonical newline-terminated UTF-8 bytes for one v3 step result."""

    payload = step_result_v3_to_json(
        result,
        provenance=provenance,
        provenance_bytes=provenance_bytes,
        provenance_path=provenance_path,
    )
    return (
        json.dumps(
            payload,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def encode_provenance_step_transaction(
    result: StepResult,
    provenance: RunProvenanceV2,
) -> tuple[bytes, bytes]:
    """Encode an out-of-process transaction: provenance frame before terminal v3."""

    prov_frame = run_provenance_v2_to_bytes(provenance)
    v3_frame = step_result_v3_to_bytes(result, provenance_bytes=prov_frame)
    return prov_frame, v3_frame


def decode_provenance_step_transaction(
    frames: Sequence[bytes],
) -> tuple[RunProvenanceV2, StepResult]:
    """Atomically verify and decode a provenance-then-v3 out-of-process batch."""

    if not isinstance(frames, Sequence) or isinstance(frames, (bytes, str)):
        _fail("frames", "expected a two-frame sequence")
    if len(frames) != 2:
        _fail(
            "frames",
            "expected exact two frames: simllm-run-provenance-v2 before simllm-step-result-v3",
        )
    prov_frame, v3_frame = frames[0], frames[1]
    if not isinstance(prov_frame, bytes) or not isinstance(v3_frame, bytes):
        _fail("frames", "transaction frames must be bytes")
    if not v3_frame.endswith(b"\n") or v3_frame.endswith(b"\n\n"):
        _fail("frames[1]", "expected single-LF-terminated UTF-8 JSON frame")
    try:
        v3_payload = json.loads(v3_frame.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("frames[1]: invalid UTF-8 JSON") from exc
    result = step_result_v3_from_json(v3_payload, provenance_bytes=prov_frame)
    assert result.run_provenance_ref is not None
    provenance = verify_canonical_run_provenance_v2_bytes(
        prov_frame,
        result.run_provenance_ref.sha256,
    )
    if step_result_v3_to_bytes(result, provenance_bytes=prov_frame) != v3_frame:
        _fail("frames[1]", "non-canonical v3 step-result byte layout")
    return provenance, result


__all__ = [
    "StepResultStream",
    "decode_provenance_step_transaction",
    "encode_provenance_step_transaction",
    "step_result_from_json",
    "step_result_to_json",
    "step_result_v3_from_json",
    "step_result_v3_to_bytes",
    "step_result_v3_to_json",
    "step_results_from_jsonl",
]
