"""Unit tests for BACK-50 second-device effective-hardware projection and reader."""

from __future__ import annotations

import copy
import hashlib
import json
from types import MappingProxyType
from typing import Any

import pytest

from examples.rnic_records_v3.run_study import EFFECTIVE_HASHES, _allocation, _fabric
from simllm.backends.rnic_records import (
    RNIC_EFFECTIVE_HARDWARE_HOST_MEMORY_SCHEMA,
    RNIC_EFFECTIVE_HARDWARE_SCHEMA,
    RNIC_EFFECTIVE_HARDWARE_SUBMISSION_SCHEMA,
    RNIC_SESSION_CONFIG_SCHEMA,
    RnicHardwareMode,
    RnicWqeAuthority,
    rnic_session_config_from_json,
)


def _canonical_sha256(effective: dict[str, Any]) -> str:
    raw = json.dumps(
        effective, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _wrap_config(effective: dict[str, Any]) -> dict[str, Any]:
    return {
        "authority": RnicWqeAuthority.NATIVE.value,
        "effective_hardware": copy.deepcopy(effective),
        "hardware_config_sha256": _canonical_sha256(effective),
        "hardware_mode": RnicHardwareMode.STRUCTURAL.value,
        "schema": RNIC_SESSION_CONFIG_SCHEMA,
        "session_id": "test-back50",
        "transport_policy": "rnic-nn",
    }


def _base_v3_second_device() -> dict[str, Any]:
    fabric = _fabric()
    fabric["host_endpoint_id"] = 4000
    registry = {
        "mpt_entry_bytes": 64,
        "mpt_first_byte_offset": 0,
        "mtt_entry_bytes": 8,
        "mtt_first_byte_offset": 0,
        "queue_page_list_entry_bytes": 8,
        "queue_page_list_first_byte_offset": 0,
        "translation_path_id": 2,
    }
    rnic_allocs = [
        _allocation(21, "qpc_icm", "queue_pair", 19, "host_pinned_memory", 2, 1, 1, 256),
        _allocation(22, "sq_ring", "send_queue", 201, "host_pinned_memory", 2, 2, 1, 1024),
        _allocation(23, "rq_ring", "receive_queue", 202, "host_pinned_memory", 2, 3, 1, 1024),
        _allocation(
            24, "cq_ring", "completion_queue", 203, "host_pinned_memory", 2, 4, 1, 1024
        ),
        _allocation(
            25, "doorbell_record", "send_queue", 201, "host_pinned_memory", 2, 5, 1, 4
        ),
        _allocation(
            26,
            "data_region",
            "memory_region",
            177,
            "host_pinned_memory",
            2,
            6,
            2,
            8192,
            mkey=177,
        ),
    ]
    gpu_alloc = {
        "allocation_id": 81,
        "device_owner_id": 930,
        "endpoint": "gpu_memory",
        "length_bytes": 65536,
        "mkey": 277,
        "object_kind": "data_region",
        "owner_id": 277,
        "owner_kind": "memory_region",
        "pages": {
            "page_size_bytes": 4096,
            "physical_page_addresses": [
                0x600000000 + (32 + page) * 4096 for page in range(16)
            ],
        },
        "path_id": 3,
        "virtual_address": 0x500000000 + 32 * 4096,
    }
    return {
        "dma": {
            "enabled": True,
            "fabric": fabric,
            "fabric_endpoint_id": 4001,
            "fabric_scope": "shared",
            "gpu_devices": [
                {
                    "endpoint_id": 4002,
                    "gpu_id": 1,
                    "memory": {
                        "allocations": [gpu_alloc],
                        "device_owner_id": 930,
                        "enabled": True,
                        "memory_scope": "shared",
                        "peer_read_grants": [920],
                        "registry": copy.deepcopy(registry),
                    },
                    "ordering_domain": 31,
                    "requester_id": 9101,
                }
            ],
            "work_queue": {
                "pcie_completion_ordering_domain": 14,
                "pcie_cq_first_byte_offset": 0,
                "pcie_cq_memory_path_id": 2,
                "pcie_cqe_bytes": 64,
                "pcie_doorbell_record_bytes": 4,
                "pcie_doorbell_record_first_byte_offset": 0,
                "pcie_doorbell_record_path_id": 2,
                "pcie_sq_first_byte_offset": 0,
                "pcie_sq_memory_path_id": 2,
                "pcie_submission_ordering_domain": 15,
                "pcie_uar_doorbell_bytes": 8,
                "pcie_uar_first_byte_offset": 0,
                "pcie_uar_path_id": 1,
                "pcie_wqe_bytes": 64,
            },
        },
        "host_memory": {
            "allocations": rnic_allocs,
            "device_owner_id": 920,
            "enabled": True,
            "peer_read_grants": [930],
            "registry": registry,
            "work_queue": {
                "cq_ring_allocation_id": 24,
                "doorbell_record_allocation_id": 25,
                "qpc_context_bytes": 256,
                "qpc_icm_allocation_id": 21,
                "rq_ring_allocation_id": 23,
                "sq_ring_allocation_id": 22,
            },
        },
        "network": {"enabled": False},
        "qpc": {"enabled": True},
        "schema": RNIC_EFFECTIVE_HARDWARE_SUBMISSION_SCHEMA,
        "submission": {
            "cq_consumer_id": 8101,
            "cq_consumer_kind": "host_cpu_driver",
            "descriptor_queue_allocation_id": 0,
            "descriptor_queue_endpoint": "none",
            "descriptor_writer_id": 0,
            "descriptor_writer_kind": "none",
            "producer_id": 7101,
            "producer_kind": "host_cpu_driver",
            "producer_shape": "host_cpu_driver",
            "queue_endpoint": "host_pinned_memory",
            "rnic_requester_id": 9100,
            "uar_mapping_owner": "host_cpu",
        },
        "work_queue": {
            "cq_depth": 16,
            "qpc_lookup_service_ps": 0,
            "scheduler_service_ps": 0,
            "sq_depth": 16,
        },
    }


def test_second_device_v3_and_v1_ingestion_and_recursive_freeze() -> None:
    eff = _base_v3_second_device()
    parsed = rnic_session_config_from_json(_wrap_config(eff))
    assert parsed.effective_hardware is not None
    assert isinstance(parsed.effective_hardware, MappingProxyType)
    gpus = parsed.effective_hardware["dma"]["gpu_devices"]
    assert isinstance(gpus, tuple) and len(gpus) == 1
    assert gpus[0]["endpoint_id"] == 4002
    assert gpus[0]["memory"]["peer_read_grants"] == (920,)
    assert parsed.effective_hardware["host_memory"]["peer_read_grants"] == (930,)
    with pytest.raises(TypeError):
        gpus[0]["memory"]["enabled"] = False  # type: ignore[index]

    # v1 attributed + memory-disabled GPU
    v1_eff = {
        "dma": {
            "enabled": True,
            "fabric": copy.deepcopy(eff["dma"]["fabric"]),
            "fabric_endpoint_id": 4001,
            "fabric_scope": "shared",
            "gpu_devices": [
                {
                    "endpoint_id": 4002,
                    "gpu_id": 1,
                    "memory": {"enabled": False},
                    "ordering_domain": 31,
                    "requester_id": 9101,
                }
            ],
            "work_queue": copy.deepcopy(eff["dma"]["work_queue"]),
        },
        "network": {"enabled": False},
        "qpc": {"enabled": True},
        "schema": RNIC_EFFECTIVE_HARDWARE_SCHEMA,
        "work_queue": copy.deepcopy(eff["work_queue"]),
    }
    parsed_v1 = rnic_session_config_from_json(_wrap_config(v1_eff))
    assert parsed_v1.effective_hardware is not None
    assert parsed_v1.effective_hardware["dma"]["gpu_devices"][0]["memory"] == {
        "enabled": False
    }


def test_unattributed_v2_hash_remains_byte_identical() -> None:
    from examples.rnic_records_v3.run_study import _effective_v2

    eff = _base_v3_second_device()
    del eff["dma"]["fabric"]["host_endpoint_id"]
    del eff["dma"]["fabric_endpoint_id"]
    del eff["dma"]["gpu_devices"]
    eff["dma"]["fabric_scope"] = "owned"
    eff["dma"]["work_queue"]["pcie_completion_ordering_domain"] = 406
    eff["dma"]["work_queue"]["pcie_submission_ordering_domain"] = 403
    eff["work_queue"]["qpc_lookup_service_ps"] = _effective_v2()["work_queue"][  # type: ignore[index]
        "qpc_lookup_service_ps"
    ]
    eff["work_queue"]["scheduler_service_ps"] = _effective_v2()["work_queue"][  # type: ignore[index]
        "scheduler_service_ps"
    ]
    del eff["host_memory"]["peer_read_grants"]
    del eff["submission"]
    eff["schema"] = RNIC_EFFECTIVE_HARDWARE_HOST_MEMORY_SCHEMA
    assert _canonical_sha256(eff) == EFFECTIVE_HASHES["v2"]
    parsed = rnic_session_config_from_json(_wrap_config(eff))
    assert parsed.hardware_config_sha256 == EFFECTIVE_HASHES["v2"]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda e: e["dma"]["fabric"].__setitem__("host_endpoint_id", 0),
        lambda e: e["dma"].__setitem__("fabric_endpoint_id", 0),
        lambda e: e["dma"]["fabric"].pop("host_endpoint_id"),
        lambda e: e["dma"].__setitem__("fabric_endpoint_id", 4000),
        lambda e: e["host_memory"]["allocations"][-1].update(
            {"endpoint": "gpu_memory", "path_id": 3}
        ),
        lambda e: e["host_memory"].__setitem__("peer_read_grants", []),
        lambda e: e["host_memory"].__setitem__("peer_read_grants", [0]),
        lambda e: e["host_memory"].__setitem__("peer_read_grants", [920]),
        lambda e: e["host_memory"].__setitem__("peer_read_grants", [940, 930]),
        lambda e: e["dma"].__setitem__("gpu_devices", []),
        lambda e: e["dma"].__setitem__("fabric_scope", "owned"),
        lambda e: e["dma"]["gpu_devices"][0].__setitem__("gpu_id", 0),
        lambda e: e["dma"]["gpu_devices"][0].__setitem__("requester_id", 1 << 32),
        lambda e: e["dma"]["gpu_devices"][0].__setitem__("endpoint_id", 4001),
        lambda e: e["dma"]["gpu_devices"][0].__setitem__("ordering_domain", 15),
        lambda e: e["dma"]["gpu_devices"][0]["memory"].__setitem__("enabled", False),
        lambda e: e["dma"]["gpu_devices"][0]["memory"].__setitem__(
            "device_owner_id", 920
        ),
        lambda e: e["dma"]["gpu_devices"][0]["memory"]["allocations"][0].__setitem__(
            "allocation_id", 26
        ),
        lambda e: e["dma"]["gpu_devices"][0]["memory"]["allocations"][0].__setitem__(
            "owner_id", 999
        ),
        lambda e: e["dma"]["gpu_devices"][0]["memory"].__setitem__(
            "peer_read_grants", [930]
        ),
    ],
)
def test_second_device_reader_rejects_malformed_blocks(mutator: Any) -> None:
    eff = _base_v3_second_device()
    mutator(eff)
    with pytest.raises((TypeError, ValueError)):
        rnic_session_config_from_json(_wrap_config(eff))
