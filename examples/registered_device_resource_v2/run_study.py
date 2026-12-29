"""Pre-registered CORE-50 study: registered-device ResourceReference v2 schemas."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _a100_registry_json() -> dict[str, Any]:
    return {
        "schema": "simllm-device-resource-registry-v1",
        "device_kind_id": "nvidia-a100-sxm4-80gb",
        "active_axis_ids": [
            "copy-ce-bytes",
            "hbm-bytes",
            "nvlink-peer-bytes",
            "sm-cycles",
        ],
        "axes": [
            {
                "axis_id": "copy-ce-bytes",
                "axis_class": "throughput",
                "service_scope": "shared",
                "base_unit": "bytes",
                "clock_domain_id": None,
                "capacity_source_id": "a100-envelope-v1",
                "rate": {"numerator": 1, "denominator": 40},
                "residency_capacity": None,
                "exclusive_capacity": None,
            },
            {
                "axis_id": "hbm-bytes",
                "axis_class": "throughput",
                "service_scope": "shared",
                "base_unit": "bytes",
                "clock_domain_id": None,
                "capacity_source_id": "a100-envelope-v1",
                "rate": {"numerator": 2, "denominator": 1},
                "residency_capacity": None,
                "exclusive_capacity": None,
            },
            {
                "axis_id": "nvlink-peer-bytes",
                "axis_class": "throughput",
                "service_scope": "shared",
                "base_unit": "bytes",
                "clock_domain_id": None,
                "capacity_source_id": "a100-envelope-v1",
                "rate": {"numerator": 3, "denominator": 10},
                "residency_capacity": None,
                "exclusive_capacity": None,
            },
            {
                "axis_id": "sm-cycles",
                "axis_class": "throughput",
                "service_scope": "shared",
                "base_unit": "cycles",
                "clock_domain_id": "sm-clock",
                "capacity_source_id": "a100-envelope-v1",
                "rate": {"numerator": 141, "denominator": 100000},
                "residency_capacity": None,
                "exclusive_capacity": None,
            },
        ],
    }


def _gh200_registry_json() -> dict[str, Any]:
    return {
        "schema": "simllm-device-resource-registry-v1",
        "device_kind_id": "nvidia-gh200-96gb",
        "active_axis_ids": ["hbm3-bytes", "sm90-cycles"],
        "axes": [
            {
                "axis_id": "hbm3-bytes",
                "axis_class": "throughput",
                "service_scope": "shared",
                "base_unit": "bytes",
                "clock_domain_id": None,
                "capacity_source_id": "gh200-envelope-v1",
                "rate": {"numerator": 4, "denominator": 1},
                "residency_capacity": None,
                "exclusive_capacity": None,
            },
            {
                "axis_id": "sm90-cycles",
                "axis_class": "throughput",
                "service_scope": "shared",
                "base_unit": "cycles",
                "clock_domain_id": "sm-clock",
                "capacity_source_id": "gh200-envelope-v1",
                "rate": {"numerator": 198, "denominator": 100000},
                "residency_capacity": None,
                "exclusive_capacity": None,
            },
        ],
    }


def check_only() -> dict[str, Any]:
    """Re-derive frozen SHA-256 digests and attribution sums with stdlib only."""

    exp = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    if exp.get("schema") != "simllm-registered-device-resource-v2-expectations-v1":
        raise ValueError("unexpected expectations schema")

    if _sha256(_canonical(_a100_registry_json())) != exp["frozen_registries"]["a100"]["registry_sha256"]:
        raise AssertionError("A100 registry SHA-256 mismatch")
    if _sha256(_canonical(_gh200_registry_json())) != exp["frozen_registries"]["gh200"]["registry_sha256"]:
        raise AssertionError("GH200 registry SHA-256 mismatch")

    v1_event = {
        "schema": "simllm-completion-event-v1",
        "execution_id": "exec-v1-lock",
        "operation_id": "op-compute-0",
        "phase": "completed",
        "timestamp_ps": 1250000,
        "resource": {"kind": "gpu-scheduler", "resource_id": "gpu0:scheduler"},
        "completed_bytes": 4096,
        "subject_object_id": None,
    }
    v1_result = {
        "schema": "simllm-execution-result-v1",
        "execution_id": "exec-v1-lock",
        "completed_at_ps": 1250000,
        "events": [v1_event],
        "quiesced_at_ps": 1250000,
    }
    locks = exp["v1_compatibility_locks"]
    if len(_canonical(v1_event)) != locks["v1_event_bytes"] or _sha256(_canonical(v1_event)) != locks["v1_event_sha256"]:
        raise AssertionError("v1 event lock mismatch")
    if len(_canonical(v1_result)) != locks["v1_result_bytes"] or _sha256(_canonical(v1_result)) != locks["v1_result_sha256"]:
        raise AssertionError("v1 result lock mismatch")

    sweep = exp["attribution_sweep"]
    for row in sweep["rows"]:
        if sum(row["expected_attribution"].values()) != sweep["operation_completed_at_ps"]:
            raise AssertionError("attribution row does not conserve operation latency")

    p_oracle = exp["core8_pipeline_oracle"]
    if sum(p_oracle["prefill_attribution"].values()) != p_oracle["ttft_ps"]:
        raise AssertionError("prefill attribution sum != ttft_ps")
    if sum(p_oracle["decode_attribution"].values()) != p_oracle["decode_latency_ps"]:
        raise AssertionError("decode attribution sum != decode_latency_ps")

    refusal_count = sum(len(items) for items in exp["refusal_families"].values())
    if refusal_count != 16:
        raise AssertionError(f"expected 16 refusal instances, got {refusal_count}")
    return {
        "exact_rows": 14,
        "refusal_instances": refusal_count,
        "status": "OK",
    }


def _assert_outside_repo(run_dir: Path) -> None:
    resolved = run_dir.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
    except ValueError:
        return
    raise ValueError(f"run_dir {resolved} must lie outside {REPO_ROOT}")


def _capture(fn: Any, expected_excs: tuple[type[BaseException], ...] = (ValueError, TypeError)) -> dict[str, Any]:
    try:
        fn()
    except expected_excs as exc:
        return {
            "message": str(exc),
            "passed": True,
            "raised": type(exc).__name__,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "message": str(exc),
            "passed": False,
            "raised": type(exc).__name__,
        }
    return {
        "message": None,
        "passed": False,
        "raised": None,
    }


def run_study(run_dir: Path) -> dict[str, Any]:
    check_only()
    _assert_outside_repo(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    exp = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))

    from simllm.core import (
        BOOKKEEPING_V2_SCHEMA,
        COMPLETION_EVENT_V2_SCHEMA,
        EXECUTION_RESULT_V2_SCHEMA,
        REGISTERED_DEVICE_RESOURCE_KIND,
        BookkeepingScope,
        CollectiveWork,
        CompletionEvent,
        CompletionReducer,
        ComputeWork,
        CreatedObjectKind,
        CreatedObjectRecord,
        CreatedObjectRef,
        CriticalPathBreakdown,
        DmaWork,
        EventPhase,
        ExecutionGraph,
        ExecutionOperation,
        ExecutionResult,
        KvCacheAction,
        KvCacheWork,
        LatencyOwner,
        ObjectOwner,
        OperationCorrelation,
        ProcessingStage,
        QueueVisit,
        RegisteredDeviceRegistryView,
        RegisteredDeviceResourceRef,
        RequestBookkeeper,
        RequestPhase,
        ResourceKind,
        ResourceRef,
        RuntimeCriticalSegment,
        RuntimeOperationRecord,
        RuntimeReport,
        ScheduledRequest,
        StagePhase,
        StageRecord,
        StepRecord,
        VirtualClock,
        bookkeeping_ledger_from_json,
        bookkeeping_ledger_to_json,
        bookkeeping_ledger_v2_from_json,
        bookkeeping_ledger_v2_to_json,
        check_bookkeeping_projection,
        check_completion_event_projection,
        completion_event_from_json,
        completion_event_to_json,
        completion_event_v2_from_json,
        completion_event_v2_to_json,
        critical_path_attribution_for_visits,
        execution_result_from_json,
        execution_result_to_json,
        execution_result_v2_from_json,
        execution_result_v2_to_json,
    )

    a100_view = RegisteredDeviceRegistryView.from_registry_json(_a100_registry_json())
    gh200_view = RegisteredDeviceRegistryView.from_registry_json(_gh200_registry_json())
    catalog = {
        a100_view.registry_sha256: a100_view,
        gh200_view.registry_sha256: gh200_view,
    }

    a100_sm = RegisteredDeviceResourceRef(
        registry_sha256=a100_view.registry_sha256,
        device_kind_id="nvidia-a100-sxm4-80gb",
        device_instance_id="gpu-0",
        axis_id="sm-cycles",
        resource_instance_id="sm-0",
        latency_owner=LatencyOwner.KERNEL_PS,
    )
    a100_hbm = RegisteredDeviceResourceRef(
        registry_sha256=a100_view.registry_sha256,
        device_kind_id="nvidia-a100-sxm4-80gb",
        device_instance_id="gpu-0",
        axis_id="hbm-bytes",
        resource_instance_id="hbm-0",
        latency_owner=LatencyOwner.KV_PS,
    )
    a100_ce = RegisteredDeviceResourceRef(
        registry_sha256=a100_view.registry_sha256,
        device_kind_id="nvidia-a100-sxm4-80gb",
        device_instance_id="gpu-0",
        axis_id="copy-ce-bytes",
        resource_instance_id="ce-0",
        latency_owner=LatencyOwner.DMA_PS,
    )
    a100_nvl = RegisteredDeviceResourceRef(
        registry_sha256=a100_view.registry_sha256,
        device_kind_id="nvidia-a100-sxm4-80gb",
        device_instance_id="gpu-0",
        axis_id="nvlink-peer-bytes",
        resource_instance_id="nvl-0",
        latency_owner=LatencyOwner.COLLECTIVE_PS,
    )
    gh200_hbm = RegisteredDeviceResourceRef(
        registry_sha256=gh200_view.registry_sha256,
        device_kind_id="nvidia-gh200-96gb",
        device_instance_id="gh200-0",
        axis_id="hbm3-bytes",
        resource_instance_id="hbm3-0",
        latency_owner=LatencyOwner.KV_PS,
    )
    gh200_sm = RegisteredDeviceResourceRef(
        registry_sha256=gh200_view.registry_sha256,
        device_kind_id="nvidia-gh200-96gb",
        device_instance_id="gh200-0",
        axis_id="sm90-cycles",
        resource_instance_id="sm90-0",
        latency_owner=LatencyOwner.KERNEL_PS,
    )

    sample_v2_event = CompletionEvent(
        execution_id="exec-sample",
        operation_id="op-0",
        phase=EventPhase.COMPLETED,
        timestamp_ps=500_000,
        resource=a100_sm,
        completed_bytes=4096,
    )
    sample_v2_event_json = completion_event_v2_to_json(
        sample_v2_event, registries=catalog
    )
    sample_v2_result = ExecutionResult(
        execution_id="exec-sample",
        completed_at_ps=500_000,
        events=(sample_v2_event,),
        quiesced_at_ps=500_000,
    )
    sample_bk = RequestBookkeeper()
    sample_bk.append(sample_v2_event)
    sample_ledger = sample_bk.snapshot()

    # ------------------------------------------------------------------
    # Stage 1: Scored genuine-risk refusal matrix (16 instances, 4 families)
    # ------------------------------------------------------------------
    r_axis_rows = [
        {
            "id": "RA1_bare_axis_id_in_queue_visit",
            **_capture(
                lambda: QueueVisit(
                    execution_id="e0",
                    operation_id="op0",
                    resource="sm-cycles",  # type: ignore[arg-type]
                    submitted_at_ps=0,
                    eligible_at_ps=0,
                    started_at_ps=0,
                    finished_at_ps=100,
                    completed_at_ps=100,
                ),
                (TypeError, ValueError),
            ),
        },
        {
            "id": "RA2_base_unit_string_in_completion_event",
            **_capture(
                lambda: completion_event_v2_to_json(
                    CompletionEvent(
                        execution_id="e0",
                        operation_id="op0",
                        phase=EventPhase.COMPLETED,
                        timestamp_ps=100,
                        resource="cycles",  # type: ignore[arg-type]
                    ),
                    registries=catalog,
                ),
                (ValueError,),
            ),
        },
        {
            "id": "RA3_capacity_source_string_in_bookkeeping",
            **_capture(
                lambda: RequestBookkeeper().append(
                    CompletionEvent(
                        execution_id="e0",
                        operation_id="op0",
                        phase=EventPhase.COMPLETED,
                        timestamp_ps=100,
                        resource="a100-envelope-v1",  # type: ignore[arg-type]
                    )
                ),
                (ValueError,),
            ),
        },
        {
            "id": "RA4_axis_id_as_wire_kind_discriminator",
            **_capture(
                lambda: completion_event_v2_from_json(
                    {
                        **sample_v2_event_json,
                        "resource": {"kind": "sm-cycles", "resource_id": "gpu-0"},
                    },
                    registries=catalog,
                ),
                (ValueError,),
            ),
        },
    ]

    conflicting_hbm = RegisteredDeviceResourceRef(
        registry_sha256=a100_view.registry_sha256,
        device_kind_id="nvidia-a100-sxm4-80gb",
        device_instance_id="gpu-0",
        axis_id="hbm-bytes",
        resource_instance_id="hbm-0",
        latency_owner=LatencyOwner.KERNEL_PS,
    )

    def _append_conflicting_bookkeeper() -> None:
        bk = RequestBookkeeper()
        bk.append(
            CompletionEvent(
                execution_id="e0",
                operation_id="op0",
                phase=EventPhase.STARTED,
                timestamp_ps=100,
                resource=a100_hbm,
            )
        )
        bk.append(
            CompletionEvent(
                execution_id="e0",
                operation_id="op0",
                phase=EventPhase.COMPLETED,
                timestamp_ps=200,
                resource=conflicting_hbm,
            )
        )
    r_registry_rows = [
        {
            "id": "RL1_missing_registry_catalog",
            **_capture(
                lambda: completion_event_v2_to_json(sample_v2_event, registries=None),
                (ValueError,),
            ),
        },
        {
            "id": "RL2_unknown_registry_sha256",
            **_capture(
                lambda: completion_event_v2_to_json(
                    CompletionEvent(
                        execution_id="e0",
                        operation_id="op0",
                        phase=EventPhase.COMPLETED,
                        timestamp_ps=100,
                        resource=RegisteredDeviceResourceRef(
                            registry_sha256="f" * 64,
                            device_kind_id="nvidia-a100-sxm4-80gb",
                            device_instance_id="gpu-0",
                            axis_id="sm-cycles",
                            resource_instance_id="sm-0",
                            latency_owner=LatencyOwner.KERNEL_PS,
                        ),
                    ),
                    registries=catalog,
                ),
                (ValueError,),
            ),
        },
        {
            "id": "RL3_mismatched_device_kind_id",
            **_capture(
                lambda: completion_event_v2_to_json(
                    CompletionEvent(
                        execution_id="e0",
                        operation_id="op0",
                        phase=EventPhase.COMPLETED,
                        timestamp_ps=100,
                        resource=RegisteredDeviceResourceRef(
                            registry_sha256=a100_view.registry_sha256,
                            device_kind_id="nvidia-gh200-96gb",
                            device_instance_id="gpu-0",
                            axis_id="sm-cycles",
                            resource_instance_id="sm-0",
                            latency_owner=LatencyOwner.KERNEL_PS,
                        ),
                    ),
                    registries=catalog,
                ),
                (ValueError,),
            ),
        },
        {
            "id": "RL4_unregistered_axis_id",
            **_capture(
                lambda: completion_event_v2_to_json(
                    CompletionEvent(
                        execution_id="e0",
                        operation_id="op0",
                        phase=EventPhase.COMPLETED,
                        timestamp_ps=100,
                        resource=RegisteredDeviceResourceRef(
                            registry_sha256=a100_view.registry_sha256,
                            device_kind_id="nvidia-a100-sxm4-80gb",
                            device_instance_id="gpu-0",
                            axis_id="tensor-tmem-bytes",
                            resource_instance_id="tmem-0",
                            latency_owner=LatencyOwner.KERNEL_PS,
                        ),
                    ),
                    registries=catalog,
                ),
                (ValueError,),
            ),
        },
        {
            "id": "RL5_conflicting_instance_tuple_in_run",
            "passed": (
                _capture(
                    lambda: execution_result_v2_to_json(
                        ExecutionResult(
                            execution_id="e0",
                            completed_at_ps=200,
                            events=(
                                CompletionEvent(
                                    execution_id="e0",
                                    operation_id="op0",
                                    phase=EventPhase.STARTED,
                                    timestamp_ps=100,
                                    resource=a100_hbm,
                                ),
                                CompletionEvent(
                                    execution_id="e0",
                                    operation_id="op0",
                                    phase=EventPhase.COMPLETED,
                                    timestamp_ps=200,
                                    resource=conflicting_hbm,
                                ),
                            ),
                        ),
                        registries=catalog,
                    ),
                    (ValueError,),
                )["passed"]
                and _capture(
                    _append_conflicting_bookkeeper,
                    (ValueError,),
                )["passed"]
            ),
            "raised": "ValueError",
        },
    ]

    v1_legacy_event = CompletionEvent(
        execution_id="exec-v1-lock",
        operation_id="op-compute-0",
        phase=EventPhase.COMPLETED,
        timestamp_ps=1_250_000,
        resource=ResourceRef(ResourceKind.GPU_SCHEDULER, "gpu0:scheduler"),
        completed_bytes=4096,
    )
    v1_legacy_event_json = completion_event_to_json(v1_legacy_event)
    v1_legacy_result_json = execution_result_to_json(
        ExecutionResult(
            execution_id="exec-v1-lock",
            completed_at_ps=1_250_000,
            events=(v1_legacy_event,),
            quiesced_at_ps=1_250_000,
        )
    )
    v1_bk = RequestBookkeeper()
    v1_bk.append(v1_legacy_event)
    v1_ledger_json = bookkeeping_ledger_to_json(v1_bk.snapshot())
    v2_result_json = execution_result_v2_to_json(sample_v2_result, registries=catalog)
    v2_ledger_json = bookkeeping_ledger_v2_to_json(sample_ledger, registries=catalog)

    r_schema_rows = [
        {
            "id": "RS1_v1_writers_reject_registered_device_ref",
            "passed": (
                _capture(lambda: completion_event_to_json(sample_v2_event), (ValueError,))["passed"]
                and _capture(lambda: execution_result_to_json(sample_v2_result), (ValueError,))["passed"]
                and _capture(lambda: bookkeeping_ledger_to_json(sample_ledger), (ValueError,))["passed"]
            ),
            "raised": "ValueError",
        },
        {
            "id": "RS2_v1_readers_reject_registered_device_wire_object",
            "passed": (
                _capture(
                    lambda: completion_event_from_json(
                        {
                            **v1_legacy_event_json,
                            "resource": sample_v2_event_json["resource"],
                        }
                    ),
                    (ValueError,),
                )["passed"]
                and _capture(
                    lambda: bookkeeping_ledger_from_json(
                        {
                            "schema": "simllm-request-bookkeeping-v1",
                            "entries": v2_ledger_json["entries"],
                        }
                    ),
                    (ValueError,),
                )["passed"]
            ),
            "raised": "ValueError",
        },
        {
            "id": "RS3_v1_readers_reject_v2_schemas",
            "passed": (
                _capture(lambda: completion_event_from_json(sample_v2_event_json), (ValueError,))["passed"]
                and _capture(lambda: execution_result_from_json(v2_result_json), (ValueError,))["passed"]
                and _capture(lambda: bookkeeping_ledger_from_json(v2_ledger_json), (ValueError,))["passed"]
            ),
            "raised": "ValueError",
        },
        {
            "id": "RS4_v2_readers_reject_v1_schemas_and_nested_v1_events",
            "passed": (
                _capture(
                    lambda: completion_event_v2_from_json(
                        v1_legacy_event_json, registries=catalog
                    ),
                    (ValueError,),
                )["passed"]
                and _capture(
                    lambda: execution_result_v2_from_json(
                        v1_legacy_result_json, registries=catalog
                    ),
                    (ValueError,),
                )["passed"]
                and _capture(
                    lambda: execution_result_v2_from_json(
                        {
                            "schema": EXECUTION_RESULT_V2_SCHEMA,
                            "execution_id": "exec-v1-lock",
                            "completed_at_ps": 1_250_000,
                            "events": [v1_legacy_event_json],
                            "quiesced_at_ps": 1_250_000,
                        },
                        registries=catalog,
                    ),
                    (ValueError,),
                )["passed"]
                and _capture(
                    lambda: bookkeeping_ledger_v2_from_json(
                        v1_ledger_json, registries=catalog
                    ),
                    (ValueError,),
                )["passed"]
            ),
            "raised": "ValueError",
        },
    ]

    r_wire_rows = [
        {
            "id": "RW1_unknown_latency_owner",
            **_capture(
                lambda: completion_event_v2_from_json(
                    {
                        **sample_v2_event_json,
                        "resource": {
                            **sample_v2_event_json["resource"],
                            "latency_owner": "sm_ps",
                        },
                    },
                    registries=catalog,
                ),
                (ValueError,),
            ),
        },
        {
            "id": "RW2_blank_device_or_resource_instance",
            "passed": (
                _capture(
                    lambda: RegisteredDeviceResourceRef(
                        registry_sha256=a100_view.registry_sha256,
                        device_kind_id="nvidia-a100-sxm4-80gb",
                        device_instance_id="   ",
                        axis_id="sm-cycles",
                        resource_instance_id="sm-0",
                        latency_owner=LatencyOwner.KERNEL_PS,
                    ),
                    (ValueError,),
                )["passed"]
                and _capture(
                    lambda: RegisteredDeviceResourceRef(
                        registry_sha256=a100_view.registry_sha256,
                        device_kind_id="nvidia-a100-sxm4-80gb",
                        device_instance_id="gpu-0",
                        axis_id="sm-cycles",
                        resource_instance_id="",
                        latency_owner=LatencyOwner.KERNEL_PS,
                    ),
                    (ValueError,),
                )["passed"]
            ),
            "raised": "ValueError",
        },
        {
            "id": "RW3_extra_or_missing_registered_device_members",
            "passed": (
                _capture(
                    lambda: completion_event_v2_from_json(
                        {
                            **sample_v2_event_json,
                            "resource": {
                                **sample_v2_event_json["resource"],
                                "rate": 2,
                            },
                        },
                        registries=catalog,
                    ),
                    (ValueError,),
                )["passed"]
                and _capture(
                    lambda: completion_event_v2_from_json(
                        {
                            **sample_v2_event_json,
                            "resource": {
                                k: v
                                for k, v in sample_v2_event_json["resource"].items()
                                if k != "latency_owner"
                            },
                        },
                        registries=catalog,
                    ),
                    (ValueError,),
                )["passed"]
            ),
            "raised": "ValueError",
        },
    ]

    # ------------------------------------------------------------------
    # Stage 2: Exact-oracle v2 round-trip, CORE-8 projection & attribution
    # ------------------------------------------------------------------
    mixed_events = (
        CompletionEvent(
            execution_id="exec-mixed",
            operation_id="op-0",
            phase=EventPhase.SUBMITTED,
            timestamp_ps=100,
            resource=ResourceRef(ResourceKind.HOST_LAUNCH_QUEUE, "host:0"),
        ),
        CompletionEvent(
            execution_id="exec-mixed",
            operation_id="op-0",
            phase=EventPhase.STARTED,
            timestamp_ps=200,
            resource=a100_sm,
        ),
        CompletionEvent(
            execution_id="exec-mixed",
            operation_id="op-0",
            phase=EventPhase.COMPLETED,
            timestamp_ps=600,
            resource=gh200_sm,
            completed_bytes=2048,
        ),
    )
    mixed_result = ExecutionResult(
        execution_id="exec-mixed",
        completed_at_ps=600,
        events=mixed_events,
        quiesced_at_ps=600,
    )
    mixed_bk = RequestBookkeeper()
    for ev in mixed_events:
        mixed_bk.append(ev)
    mixed_ledger = mixed_bk.snapshot()

    rt_event = completion_event_v2_from_json(sample_v2_event_json, registries=catalog)
    rt_result = execution_result_v2_from_json(
        execution_result_v2_to_json(mixed_result, registries=catalog),
        registries=catalog,
    )
    rt_ledger = bookkeeping_ledger_v2_from_json(
        bookkeeping_ledger_v2_to_json(mixed_ledger, registries=catalog),
        registries=catalog,
    )
    e1_rows = [
        {"id": "E1_1_event_v2_roundtrip", "passed": rt_event == sample_v2_event and sample_v2_event_json["schema"] == COMPLETION_EVENT_V2_SCHEMA},
        {"id": "E1_2_result_v2_roundtrip", "passed": rt_result == mixed_result},
        {"id": "E1_3_bookkeeping_v2_roundtrip", "passed": rt_ledger == mixed_ledger and bookkeeping_ledger_v2_to_json(mixed_ledger, registries=catalog)["schema"] == BOOKKEEPING_V2_SCHEMA},
    ]

    # E2: Full 2-step CORE-8 projection + v2 round-trip + CompletionReducer
    def _build_step(
        *,
        step_index: int,
        execution_id: str,
        released_at_ps: int,
        phase: RequestPhase,
        op_specs: list[tuple[str, Any, RegisteredDeviceResourceRef, int, int, int, int, int, tuple[str, ...]]],
        bookkeeper: RequestBookkeeper,
    ) -> tuple[StepRecord, ExecutionGraph, ExecutionResult, RuntimeReport]:
        ops: list[ExecutionOperation] = []
        visits: list[QueueVisit] = []
        events: list[CompletionEvent] = []
        op_records: list[RuntimeOperationRecord] = []
        crit_segments: list[ tuple[str, int] ] = []
        corr = OperationCorrelation(request_ids=("req-0",))

        prev_op_id: str | None = None
        prev_completed = released_at_ps
        for op_id, work, res_ref, sub_ps, elig_ps, start_ps, fin_ps, comp_ps, deps in op_specs:
            op = ExecutionOperation(
                operation_id=op_id,
                rank=0,
                logical_queue="gpu-0",
                work=work,
                depends_on=deps,
                correlation=corr,
            )
            ops.append(op)
            visit = QueueVisit(
                execution_id=execution_id,
                operation_id=op_id,
                resource=res_ref,
                submitted_at_ps=sub_ps,
                eligible_at_ps=elig_ps,
                started_at_ps=start_ps,
                finished_at_ps=fin_ps,
                completed_at_ps=comp_ps,
                service_bytes=4096 if step_index == 0 else 512,
            )
            visits.append(visit)
            for ev_phase, ts, b_cnt in (
                (EventPhase.SUBMITTED, sub_ps, None),
                (EventPhase.QUEUED, elig_ps, None),
                (EventPhase.STARTED, start_ps, None),
                (EventPhase.PROGRESS, fin_ps, visit.service_bytes),
                (EventPhase.COMPLETED, comp_ps, 4096 if step_index == 0 else 512),
            ):
                events.append(
                    CompletionEvent(
                        execution_id=execution_id,
                        operation_id=op_id,
                        phase=ev_phase,
                        timestamp_ps=ts,
                        resource=res_ref,
                        completed_bytes=b_cnt,
                    )
                )
            seg_attr = critical_path_attribution_for_visits(
                op, (visit,), prev_completed, comp_ps
            )
            ext_dep_ps = max(0, elig_ps - prev_completed)
            dev_q_ps = start_ps - max(elig_ps, prev_completed)
            op_lat_ps = comp_ps - prev_completed
            seg_bd = CriticalPathBreakdown(
                launch_queue_ps=0,
                device_queue_ps=dev_q_ps,
                service_ps=fin_ps - start_ps,
                completion_delivery_ps=comp_ps - fin_ps,
                external_dependency_ps=ext_dep_ps,
                operation_latency_ps=op_lat_ps,
                critical_path_queue_ps=ext_dep_ps + dev_q_ps,
            )
            ranks = (0, 1) if isinstance(work, CollectiveWork) else (0,)
            seg_list = [
                RuntimeCriticalSegment(
                    operation_id=op_id,
                    participant_rank=0,
                    started_at_ps=prev_completed,
                    completed_at_ps=comp_ps,
                    predecessor_operation_id=prev_op_id,
                    predecessor_participant_rank=0 if prev_op_id is not None else None,
                    breakdown=seg_bd,
                    attribution=seg_attr,
                )
            ]
            if ranks == (0, 1):
                seg_list.append(
                    RuntimeCriticalSegment(
                        operation_id=op_id,
                        participant_rank=1,
                        started_at_ps=prev_completed,
                        completed_at_ps=comp_ps,
                        predecessor_operation_id=prev_op_id,
                        predecessor_participant_rank=(
                            0 if prev_op_id is not None else None
                        ),
                        breakdown=seg_bd,
                        attribution=seg_attr,
                    )
                )
            op_records.append(
                RuntimeOperationRecord(
                    operation_id=op_id,
                    class_label=0,
                    submitted_at_ps=sub_ps,
                    eligible_at_ps=elig_ps,
                    completed_at_ps=comp_ps,
                    physical_completed_at_ps=comp_ps,
                    participant_completed_at_ps=tuple((r, comp_ps) for r in ranks),
                    critical_segments=tuple(seg_list),
                    breakdown=seg_bd,
                    attribution=seg_attr,
                    causal_predecessor_id=prev_op_id,
                    causal_predecessor_completed_at_ps=(
                        prev_completed if prev_op_id is not None else None
                    ),
                    critical_predecessor_id=prev_op_id,
                    sum_visit_wait_ps=start_ps - elig_ps,
                )
            )
            crit_segments.append((op_id, 0))
            prev_op_id = op_id
            prev_completed = comp_ps

        events_sorted = tuple(sorted(events, key=lambda item: item.timestamp_ps))
        graph = ExecutionGraph(
            execution_id=execution_id,
            step_index=step_index,
            released_at_ps=released_at_ps,
            operations=tuple(ops),
            completion_operation_ids=(ops[-1].operation_id,),
        )
        result = ExecutionResult(
            execution_id=execution_id,
            completed_at_ps=prev_completed,
            events=events_sorted,
            quiesced_at_ps=prev_completed,
        )
        report = RuntimeReport(
            execution_id=execution_id,
            authority="registered-device-v2-test",
            operations=tuple(op_records),
            visits=tuple(visits),
            wqes=(),
            sum_visit_wait_ps=sum(v.started_at_ps - v.eligible_at_ps for v in visits),
            critical_path_queue_ps=sum(
                r.breakdown.critical_path_queue_ps for r in op_records
            ),
            realized_critical_path_operation_ids=tuple(op.operation_id for op in ops),
            realized_critical_path_segments=tuple(crit_segments),
            class_service_bytes=(),
            random_draw_count=0,
        )
        for ev in events_sorted:
            bookkeeper.append(ev)
        bookkeeper.append(
            StageRecord(
                stage=ProcessingStage.COMPLETION,
                phase=StagePhase.COMPLETED,
                timestamp_ps=prev_completed,
                scope=BookkeepingScope(
                    correlation=corr,
                    step_index=step_index,
                    execution_id=execution_id,
                ),
            )
        )
        record = StepRecord(
            step_index=step_index,
            virtual_time_ps=released_at_ps,
            scheduled=[
                ScheduledRequest(
                    request_id="req-0",
                    phase=phase,
                    num_new_tokens=8 if step_index == 0 else 1,
                    context_length=8 if step_index == 0 else 9,
                )
            ],
        )
        return record, graph, result, report

    pipeline_bk = RequestBookkeeper()
    pipeline_bk.append(
        CreatedObjectRecord(
            ref=CreatedObjectRef(CreatedObjectKind.FRAMEWORK_REQUEST, "req-obj-0"),
            owner=ObjectOwner.FRAMEWORK,
            created_at_ps=0,
            scope=BookkeepingScope(
                correlation=OperationCorrelation(request_ids=("req-0",))
            ),
        )
    )
    clock = VirtualClock()
    reducer = CompletionReducer(clock, bookkeeping=pipeline_bk.snapshot())

    rec0, g0, res0, rep0 = _build_step(
        step_index=0,
        execution_id="exec-step-0",
        released_at_ps=0,
        phase=RequestPhase.PREFILL,
        op_specs=[
            ("op-kv-0", KvCacheWork(action=KvCacheAction.ALLOCATE, pool_id="kv-pool-0", byte_count=4096), a100_hbm, 0, 0, 200_000, 800_000, 800_000, ()),
            ("op-dma-0", DmaWork(descriptor_id="dma-0", source="host", destination="gpu-0", byte_count=4096), a100_ce, 800_000, 800_000, 900_000, 1_300_000, 1_300_000, ("op-kv-0",)),
            ("op-comp-0", ComputeWork(kernel="gemm-prefill", nominal_duration_ps=1_200_000, flops=8192, hbm_bytes=4096), a100_sm, 1_300_000, 1_300_000, 1_400_000, 2_600_000, 2_600_000, ("op-dma-0",)),
            ("op-coll-0", CollectiveWork(collective="all-reduce", ranks=(0, 1), payload_bytes=4096, algorithm_hint="ring"), a100_nvl, 2_600_000, 2_600_000, 2_700_000, 3_400_000, 3_400_000, ("op-comp-0",)),
        ],
        bookkeeper=pipeline_bk,
    )
    check_completion_event_projection(g0, res0, rep0, registries=catalog)
    check_bookkeeping_projection(pipeline_bk.snapshot(), g0, res0, rep0, registries=catalog)
    res0_rt = execution_result_v2_from_json(
        execution_result_v2_to_json(res0, registries=catalog), registries=catalog
    )
    step_out0 = reducer.reduce(rec0, g0, res0_rt, rep0)

    rec1, g1, res1, rep1 = _build_step(
        step_index=1,
        execution_id="exec-step-1",
        released_at_ps=3_400_000,
        phase=RequestPhase.DECODE,
        op_specs=[
            ("op-kv-1", KvCacheWork(action=KvCacheAction.READ, pool_id="kv-pool-0", byte_count=512), gh200_hbm, 3_400_000, 3_400_000, 3_500_000, 3_800_000, 3_800_000, ()),
            ("op-comp-1", ComputeWork(kernel="gemm-decode", nominal_duration_ps=800_000, flops=1024, hbm_bytes=512), gh200_sm, 3_800_000, 3_800_000, 3_900_000, 4_700_000, 4_700_000, ("op-kv-1",)),
            ("op-coll-1", CollectiveWork(collective="all-reduce", ranks=(0, 1), payload_bytes=512, algorithm_hint="ring"), a100_nvl, 4_700_000, 4_700_000, 4_800_000, 5_350_000, 5_350_000, ("op-comp-1",)),
        ],
        bookkeeper=pipeline_bk,
    )
    check_completion_event_projection(g1, res1, rep1, registries=catalog)
    check_bookkeeping_projection(pipeline_bk.snapshot(), g1, res1, rep1, registries=catalog)
    res1_rt = execution_result_v2_from_json(
        execution_result_v2_to_json(res1, registries=catalog), registries=catalog
    )
    full_ledger_rt = bookkeeping_ledger_v2_from_json(
        bookkeeping_ledger_v2_to_json(pipeline_bk.snapshot(), registries=catalog),
        registries=catalog,
    )
    step_out1 = reducer.reduce(rec1, g1, res1_rt, rep1)

    m0 = step_out0.request_metrics[0]
    m1 = step_out1.request_metrics[0]
    p_oracle = exp["core8_pipeline_oracle"]
    attr0_dict = {k: getattr(m0.attribution, k) for k in exp["closed_vocabularies"]["latency_owners"]}
    attr1_dict = {k: getattr(m1.attribution, k) for k in exp["closed_vocabularies"]["latency_owners"]}
    e2_rows = [
        {"id": "E2_1_core8_prefill_projection_and_ttft", "passed": m0.ttft_ps == p_oracle["ttft_ps"] and attr0_dict == p_oracle["prefill_attribution"]},
        {"id": "E2_2_core8_decode_projection_and_tpot", "passed": m1.tpot_ps is not None and m1.tpot_ps.numerator == p_oracle["tpot_ps"]["numerator"] and m1.tpot_ps.denominator == p_oracle["tpot_ps"]["denominator"] and attr1_dict == p_oracle["decode_attribution"]},
        {"id": "E2_3_full_v2_ledger_roundtrip_conservation", "passed": full_ledger_rt == pipeline_bk.snapshot()},
        {"id": "E2_4_zero_conservation_residual", "passed": m0.attribution.total_ps == m0.latency_ps and m1.attribution.total_ps == m1.latency_ps},
    ]

    # E3: 7-owner LatencyOwner attribution sweep
    sweep = exp["attribution_sweep"]
    vt = sweep["visit_timestamps_ps"]
    dummy_op = ExecutionOperation(
        operation_id="op-sweep",
        rank=0,
        logical_queue="gpu-0",
        work=ComputeWork(kernel="gemm-sweep", nominal_duration_ps=1_100_000, flops=1024, hbm_bytes=512),
    )
    e3_rows: list[dict[str, Any]] = []
    for row in sweep["rows"]:
        owner = LatencyOwner(row["latency_owner"])
        ref = RegisteredDeviceResourceRef(
            registry_sha256=a100_view.registry_sha256,
            device_kind_id="nvidia-a100-sxm4-80gb",
            device_instance_id="gpu-sweep",
            axis_id="sm-cycles",
            resource_instance_id=f"res-{owner.value}",
            latency_owner=owner,
        )
        visit = QueueVisit(
            execution_id="exec-sweep",
            operation_id="op-sweep",
            resource=ref,
            **vt,
        )
        attr = critical_path_attribution_for_visits(
            dummy_op,
            (visit,),
            sweep["segment_start_ps"],
            sweep["operation_completed_at_ps"],
        )
        observed_attr = {k: getattr(attr, k) for k in exp["closed_vocabularies"]["latency_owners"]}
        e3_rows.append(
            {
                "latency_owner": owner.value,
                "observed_attribution": observed_attr,
                "passed": observed_attr == row["expected_attribution"],
            }
        )

    # ------------------------------------------------------------------
    # Stage 3: Fatal structural and v1 compatibility guards (G1..G4)
    # ------------------------------------------------------------------
    fatal_findings: list[str] = []
    if [m.value for m in ResourceKind] != exp["closed_vocabularies"]["resource_kinds"]:
        fatal_findings.append("ResourceKind vocabulary changed")
    if REGISTERED_DEVICE_RESOURCE_KIND in {m.value for m in ResourceKind}:
        fatal_findings.append("registered-device leaked into ResourceKind")
    if [m.value for m in LatencyOwner] != exp["closed_vocabularies"]["latency_owners"]:
        fatal_findings.append("LatencyOwner vocabulary disagrees with LatencyAttribution")

    v1_ev_bytes = _canonical(v1_legacy_event_json)
    v1_res_bytes = _canonical(v1_legacy_result_json)
    locks = exp["v1_compatibility_locks"]
    if len(v1_ev_bytes) != locks["v1_event_bytes"] or _sha256(v1_ev_bytes) != locks["v1_event_sha256"]:
        fatal_findings.append("v1 CompletionEvent canonical bytes changed")
    if len(v1_res_bytes) != locks["v1_result_bytes"] or _sha256(v1_res_bytes) != locks["v1_result_sha256"]:
        fatal_findings.append("v1 ExecutionResult canonical bytes changed")
    if bookkeeping_ledger_to_json(bookkeeping_ledger_from_json(v1_ledger_json)) != v1_ledger_json:
        fatal_findings.append("v1 BookkeepingLedger round-trip drifted")

    # G4: Verify RegisteredDeviceRegistryView ignores demand/capacity schema details
    corrupted_capacity_reg = _a100_registry_json()
    corrupted_capacity_reg["axes"][0]["rate"] = "unparsed-by-core"
    view_ignoring_capacity = RegisteredDeviceRegistryView.from_registry_json(
        corrupted_capacity_reg
    )
    if (
        view_ignoring_capacity.device_kind_id != "nvidia-a100-sxm4-80gb"
        or list(view_ignoring_capacity.axis_ids) != exp["frozen_registries"]["a100"]["axis_ids"]
    ):
        fatal_findings.append("RegisteredDeviceRegistryView parsed or lost axis identities")

    exact_rows = e1_rows + e2_rows + e3_rows
    if not all(r["passed"] for r in exact_rows):
        fatal_findings.append("one or more exact-oracle rows failed")

    scored_all = r_axis_rows + r_registry_rows + r_schema_rows + r_wire_rows
    scored_passed = sum(1 for r in scored_all if r["passed"])
    scored_total = len(scored_all)

    status = "VOID" if fatal_findings else ("PASS" if scored_passed == scored_total else "FAIL")
    payload = {
        "exact_oracle": {
            "E1_v2_roundtrips": e1_rows,
            "E2_core8_pipeline": e2_rows,
            "E3_latency_owner_sweep": e3_rows,
            "evaluated": len(exact_rows),
            "passed": sum(1 for r in exact_rows if r["passed"]),
            "status": "HELD" if all(r["passed"] for r in exact_rows) else "FAILED",
        },
        "fatal_guards": {
            "evaluated": 4,
            "findings": fatal_findings,
            "held": 4 if not fatal_findings else 0,
            "status": "HELD" if not fatal_findings else "VOID",
        },
        "schema": "simllm-registered-device-resource-v2-results-v1",
        "scored_refusals": {
            "R_AXIS_AS_QUEUE": {
                "evaluated": len(r_axis_rows),
                "passed": sum(1 for r in r_axis_rows if r["passed"]),
                "rows": r_axis_rows,
            },
            "R_REGISTRY_LOOKUP": {
                "evaluated": len(r_registry_rows),
                "passed": sum(1 for r in r_registry_rows if r["passed"]),
                "rows": r_registry_rows,
            },
            "R_SCHEMA_BOUNDARY": {
                "evaluated": len(r_schema_rows),
                "passed": sum(1 for r in r_schema_rows if r["passed"]),
                "rows": r_schema_rows,
            },
            "R_WIRE_FIELDS": {
                "evaluated": len(r_wire_rows),
                "passed": sum(1 for r in r_wire_rows if r["passed"]),
                "rows": r_wire_rows,
            },
            "evaluated": scored_total,
            "passed": scored_passed,
        },
        "status": status,
        "study": "registered_device_resource_v2",
        "task": "CORE-50",
    }
    out_bytes = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    (run_dir / "results.json").write_bytes(out_bytes)
    return {
        "exact_oracle": f"{sum(1 for r in exact_rows if r['passed'])}/{len(exact_rows)}",
        "fatal_guards": "4/4" if not fatal_findings else f"VOID ({len(fatal_findings)})",
        "results_sha256": _sha256(out_bytes),
        "scored_refusals": f"{scored_passed}/{scored_total}",
        "status": status,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args(argv)
    if args.check_only:
        print(json.dumps(check_only(), sort_keys=True))
        return 0
    if args.run_dir is None:
        parser.error("--run requires --run-dir")
    summary = run_study(args.run_dir)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
