"""Unit tests for CORE-50 registered-device ResourceReference v2 contracts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from simllm.compute.device_model import (
    DeviceResourceAxis,
    DeviceResourceRegistry,
    ExactRate,
    ResourceAxisClass,
    ResourceServiceScope,
)
from simllm.core import (
    BOOKKEEPING_V2_SCHEMA,
    COMPLETION_EVENT_V2_SCHEMA,
    EXECUTION_RESULT_V2_SCHEMA,
    REGISTERED_DEVICE_RESOURCE_KIND,
    CompletionEvent,
    ComputeWork,
    EventPhase,
    ExecutionOperation,
    ExecutionResult,
    LatencyOwner,
    QueueVisit,
    RegisteredDeviceRegistryView,
    RegisteredDeviceResourceRef,
    RequestBookkeeper,
    ResourceKind,
    ResourceRef,
    bookkeeping_ledger_from_json,
    bookkeeping_ledger_to_json,
    bookkeeping_ledger_v2_from_json,
    bookkeeping_ledger_v2_to_json,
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

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_SCRIPT = REPO_ROOT / "examples/registered_device_resource_v2/run_study.py"


def _load_study_module():
    spec = importlib.util.spec_from_file_location(
        "registered_device_resource_v2", STUDY_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_compute_registry() -> DeviceResourceRegistry:
    axes = (
        DeviceResourceAxis(
            axis_id="hbm-bytes",
            axis_class=ResourceAxisClass.THROUGHPUT,
            service_scope=ResourceServiceScope.DEVICE_INTERNAL,
            base_unit="bytes",
            clock_domain_id=None,
            capacity_source_id="test-envelope",
            rate=ExactRate(2, 1),
            residency_capacity=None,
            exclusive_capacity=None,
        ),
        DeviceResourceAxis(
            axis_id="sm-cycles",
            axis_class=ResourceAxisClass.THROUGHPUT,
            service_scope=ResourceServiceScope.DEVICE_INTERNAL,
            base_unit="cycles",
            clock_domain_id="sm-clock",
            capacity_source_id="test-envelope",
            rate=ExactRate(141, 100000),
            residency_capacity=None,
            exclusive_capacity=None,
        ),
    )
    return DeviceResourceRegistry(
        device_kind_id="nvidia-a100-sxm4-80gb",
        active_axis_ids=("hbm-bytes", "sm-cycles"),
        axes=axes,
    )


def test_closed_vocabularies_and_registry_view_interop() -> None:
    assert REGISTERED_DEVICE_RESOURCE_KIND not in {m.value for m in ResourceKind}
    assert [m.value for m in LatencyOwner] == [
        "queue_ps",
        "kv_ps",
        "kernel_ps",
        "dma_ps",
        "collective_ps",
        "nic_ps",
        "control_ps",
    ]
    reg = _sample_compute_registry()
    view = RegisteredDeviceRegistryView.from_registry(reg)
    assert view.device_kind_id == "nvidia-a100-sxm4-80gb"
    assert view.axis_ids == ("hbm-bytes", "sm-cycles")


def test_v2_roundtrips_and_strict_v1_v2_isolation() -> None:
    reg = _sample_compute_registry()
    view = RegisteredDeviceRegistryView.from_registry(reg)
    ref = RegisteredDeviceResourceRef(
        registry_sha256=view.registry_sha256,
        device_kind_id=view.device_kind_id,
        device_instance_id="gpu-0",
        axis_id="sm-cycles",
        resource_instance_id="sm-0",
        latency_owner=LatencyOwner.KERNEL_PS,
    )
    ev_reg = CompletionEvent(
        execution_id="e0",
        operation_id="op0",
        phase=EventPhase.COMPLETED,
        timestamp_ps=1000,
        resource=ref,
        completed_bytes=512,
    )
    ev_legacy = CompletionEvent(
        execution_id="e0",
        operation_id="op0",
        phase=EventPhase.SUBMITTED,
        timestamp_ps=100,
        resource=ResourceRef(ResourceKind.HOST_LAUNCH_QUEUE, "host:0"),
    )

    with pytest.raises(ValueError):
        completion_event_to_json(ev_reg)

    ev_v2_json = completion_event_v2_to_json(ev_reg, registries=(reg,))
    assert ev_v2_json["schema"] == COMPLETION_EVENT_V2_SCHEMA
    assert ev_v2_json["resource"] == {
        "kind": "registered-device",
        "registry_sha256": view.registry_sha256,
        "device_kind_id": "nvidia-a100-sxm4-80gb",
        "device_instance_id": "gpu-0",
        "axis_id": "sm-cycles",
        "resource_instance_id": "sm-0",
        "latency_owner": "kernel_ps",
    }
    assert completion_event_v2_from_json(ev_v2_json, registries=(view,)) == ev_reg
    with pytest.raises(ValueError):
        completion_event_from_json(ev_v2_json)

    res = ExecutionResult(
        execution_id="e0",
        completed_at_ps=1000,
        events=(ev_legacy, ev_reg),
        quiesced_at_ps=1000,
    )
    with pytest.raises(ValueError):
        execution_result_to_json(res)
    res_v2_json = execution_result_v2_to_json(res, registries=(view,))
    assert res_v2_json["schema"] == EXECUTION_RESULT_V2_SCHEMA
    assert execution_result_v2_from_json(res_v2_json, registries=(view,)) == res
    with pytest.raises(ValueError):
        execution_result_from_json(res_v2_json)

    bk = RequestBookkeeper()
    bk.append(ev_legacy)
    bk.append(ev_reg)
    ledger = bk.snapshot()
    with pytest.raises(ValueError):
        bookkeeping_ledger_to_json(ledger)
    ledger_v2_json = bookkeeping_ledger_v2_to_json(ledger, registries=(view,))
    assert ledger_v2_json["schema"] == BOOKKEEPING_V2_SCHEMA
    assert bookkeeping_ledger_v2_from_json(ledger_v2_json, registries=(view,)) == ledger
    with pytest.raises(ValueError):
        bookkeeping_ledger_from_json(ledger_v2_json)


def test_bare_axis_strings_and_conflicting_instances_rejected() -> None:
    view = RegisteredDeviceRegistryView.from_registry(_sample_compute_registry())
    with pytest.raises(TypeError):
        QueueVisit(
            execution_id="e0",
            operation_id="op0",
            resource="sm-cycles",  # type: ignore[arg-type]
            submitted_at_ps=0,
            eligible_at_ps=0,
            started_at_ps=0,
            finished_at_ps=10,
            completed_at_ps=10,
        )

    r1 = RegisteredDeviceResourceRef(
        registry_sha256=view.registry_sha256,
        device_kind_id=view.device_kind_id,
        device_instance_id="gpu-0",
        axis_id="hbm-bytes",
        resource_instance_id="hbm-0",
        latency_owner=LatencyOwner.KV_PS,
    )
    r2 = RegisteredDeviceResourceRef(
        registry_sha256=view.registry_sha256,
        device_kind_id=view.device_kind_id,
        device_instance_id="gpu-0",
        axis_id="hbm-bytes",
        resource_instance_id="hbm-0",
        latency_owner=LatencyOwner.DMA_PS,
    )
    bk = RequestBookkeeper()
    bk.append(
        CompletionEvent(
            execution_id="e0",
            operation_id="op0",
            phase=EventPhase.STARTED,
            timestamp_ps=10,
            resource=r1,
        )
    )
    with pytest.raises(ValueError, match="conflicting registered resources"):
        bk.append(
            CompletionEvent(
                execution_id="e0",
                operation_id="op0",
                phase=EventPhase.COMPLETED,
                timestamp_ps=20,
                resource=r2,
            )
        )


def test_registered_visit_critical_path_attribution() -> None:
    view = RegisteredDeviceRegistryView.from_registry(_sample_compute_registry())
    op = ExecutionOperation(
        operation_id="op0",
        rank=0,
        logical_queue="gpu-0",
        work=ComputeWork(kernel="gemm", nominal_duration_ps=500, flops=100, hbm_bytes=64),
    )
    visit = QueueVisit(
        execution_id="e0",
        operation_id="op0",
        resource=RegisteredDeviceResourceRef(
            registry_sha256=view.registry_sha256,
            device_kind_id=view.device_kind_id,
            device_instance_id="gpu-0",
            axis_id="hbm-bytes",
            resource_instance_id="hbm-0",
            latency_owner=LatencyOwner.KV_PS,
        ),
        submitted_at_ps=0,
        eligible_at_ps=100,
        started_at_ps=250,
        finished_at_ps=750,
        completed_at_ps=800,
    )
    attr = critical_path_attribution_for_visits(op, (visit,), 0, 800)
    assert attr.queue_ps == 250
    assert attr.kv_ps == 550
    assert attr.total_ps == 800


def test_registered_device_resource_v2_study_check_and_run(tmp_path: Path) -> None:
    study = _load_study_module()
    assert study.check_only()["status"] == "OK"
    summary = study.run_study(tmp_path / "core50-run")
    assert summary["status"] == "PASS"
    assert summary["scored_refusals"] == "16/16"
    assert summary["exact_oracle"] == "14/14"
    assert summary["fatal_guards"] == "4/4"
