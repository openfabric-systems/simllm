import json
import sys
from types import SimpleNamespace

import pytest

from simllm.adapters.vllm import oracle
from simllm.adapters.vllm.oracle import (
    ORACLE_ENABLE_ENV,
    ORACLE_LOG_ENV,
    ORACLE_OBSERVATION_SCHEMA,
    ORACLE_SCOPE_ENV,
    _observe_allocate_slots,
    _observe_eviction,
    _observe_free,
    _observe_manager_init,
    _observe_prefix_hit,
    _observe_request_finish,
    _observe_worker_load,
    _oracle_scope,
    mark_oracle_capture_start,
    mark_oracle_request_mapping,
    mark_oracle_submission_group,
    oracle_enabled,
)


class FakeBlocks:
    def __init__(self, *groups):
        self.groups = groups

    def get_block_ids(self):
        return self.groups


def configure_sidecar(monkeypatch, tmp_path):
    path = tmp_path / "vllm-oracle.jsonl"
    monkeypatch.setenv(ORACLE_LOG_ENV, str(path))
    return path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def manager(block_size=32, num_blocks=8):
    spec = SimpleNamespace(block_size=block_size)
    group = SimpleNamespace(kv_cache_spec=spec)
    config = SimpleNamespace(kv_cache_groups=[group], num_blocks=num_blocks)
    return SimpleNamespace(kv_cache_config=config)


def test_vllm_oracle_gate_and_request_markers(monkeypatch, tmp_path):
    path = configure_sidecar(monkeypatch, tmp_path)
    assert oracle_enabled({}) is False
    assert oracle_enabled({ORACLE_ENABLE_ENV: "1"}) is True

    mark_oracle_capture_start(("r0", "r1"))
    mark_oracle_submission_group(0, ("r0", "r1"))
    mark_oracle_request_mapping(0, {"0": "r0", "1": "r1"})

    values = rows(path)
    assert [value["kind"] for value in values] == [
        "capture-start",
        "submission-group-start",
        "request-mapping",
    ]
    assert values[-1]["mappings"] == [
        {"internal_request_id": "0", "request_id": "r0"},
        {"internal_request_id": "1", "request_id": "r1"},
    ]
    assert all(value["schema"] == ORACLE_OBSERVATION_SCHEMA for value in values)


def test_vllm_oracle_scope_keeps_full_default_and_validates_kv_only():
    assert _oracle_scope({}) == "full"
    assert _oracle_scope({ORACLE_SCOPE_ENV: "kv"}) == "kv"
    with pytest.raises(ValueError, match="must be full or kv"):
        _oracle_scope({ORACLE_SCOPE_ENV: "scheduler"})


def test_vllm_kv_hooks_project_actual_results(monkeypatch, tmp_path):
    path = configure_sidecar(monkeypatch, tmp_path)
    cache = manager()

    _observe_manager_init(lambda _manager: None, cache)
    request = SimpleNamespace(request_id="internal-0")
    hit = FakeBlocks([3, 4])
    returned_hit = _observe_prefix_hit(
        lambda _manager, _request: (hit, 64, 0), cache, request
    )
    allocated = FakeBlocks([7, 8])
    returned_allocated = _observe_allocate_slots(
        lambda _manager, _request, _tokens: allocated,
        cache,
        request,
        12,
    )

    assert returned_hit == (hit, 64, 0)
    assert returned_allocated is allocated
    values = rows(path)
    assert values[0]["token_capacity"] == 256
    assert values[1]["block_ids"] == [3, 4]
    assert values[1]["token_count"] == 64
    assert values[2]["block_ids"] == [7, 8]
    assert values[2]["token_count"] == 64


def test_vllm_free_hook_records_each_manager_group_in_engine_free_order(
    monkeypatch, tmp_path
):
    path = configure_sidecar(monkeypatch, tmp_path)
    cache = manager()
    cache.get_blocks = lambda _request_id: FakeBlocks([1, 2], [7, 8, 9])
    request = SimpleNamespace(request_id="internal-0")

    returned = _observe_free(
        lambda _manager, _request: "freed",
        cache,
        request,
    )

    assert returned == "freed"
    assert rows(path) == [
        {
            "block_ids": [2, 1, 9, 8, 7],
            "kind": "release",
            "request_id": "internal-0",
            "schema": ORACLE_OBSERVATION_SCHEMA,
            "token_count": 160,
        }
    ]


def test_vllm_eviction_hook_records_only_real_eviction(monkeypatch, tmp_path):
    path = configure_sidecar(monkeypatch, tmp_path)
    pool = SimpleNamespace(hash_block_size=32)
    block = SimpleNamespace(block_id=11)

    assert _observe_eviction(lambda _pool, _block: False, pool, block) is False
    assert not path.exists()
    assert _observe_eviction(lambda _pool, _block: True, pool, block) is True

    assert rows(path) == [
        {
            "block_ids": [11],
            "kind": "eviction",
            "reason": "prefix-cache-capacity",
            "request_id": None,
            "schema": ORACLE_OBSERVATION_SCHEMA,
            "token_count": 32,
        }
    ]


def test_vllm_final_counter_is_scheduler_owned(monkeypatch, tmp_path):
    path = configure_sidecar(monkeypatch, tmp_path)
    request = SimpleNamespace(request_id="internal-0", num_preemptions=3)

    returned = _observe_request_finish(
        lambda _scheduler, _request, *, delay_free_blocks: delay_free_blocks,
        SimpleNamespace(),
        request,
        delay_free_blocks=True,
    )

    assert returned is True
    assert rows(path) == [
        {
            "kind": "request-final-counters",
            "num_preemptions": 3,
            "request_id": "internal-0",
            "schema": ORACLE_OBSERVATION_SCHEMA,
        }
    ]


def test_vllm_preemption_observer_forwards_0271_drop_stale_output(
    monkeypatch, tmp_path
):
    path = configure_sidecar(monkeypatch, tmp_path)
    cache = manager()
    cache.get_blocks = lambda _request_id: FakeBlocks([5, 6])
    scheduler = SimpleNamespace(kv_cache_manager=cache)
    request = SimpleNamespace(request_id="pressure-r0")
    calls = []

    def preempt(
        observed_scheduler,
        observed_request,
        timestamp,
        *,
        drop_stale_output=False,
    ):
        calls.append(
            (
                observed_scheduler,
                observed_request,
                timestamp,
                drop_stale_output,
            )
        )
        return "preempted"

    returned = oracle._observe_preemption(
        preempt,
        scheduler,
        request,
        1.25,
        drop_stale_output=True,
    )

    assert returned == "preempted"
    assert calls == [(scheduler, request, 1.25, True)]
    assert rows(path) == [
        {
            "block_ids": [5, 6],
            "kind": "preemption",
            "reason": "scheduler-recompute",
            "request_id": "pressure-r0",
            "schema": ORACLE_OBSERVATION_SCHEMA,
            "token_count": 64,
        }
    ]


def test_vllm_worker_qualification_records_zero_cuda_allocation_delta(
    monkeypatch, tmp_path
):
    path = configure_sidecar(monkeypatch, tmp_path)
    fake_cuda = SimpleNamespace(
        is_available=lambda: False,
        memory_allocated=lambda: 0,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    monkeypatch.setattr(oracle, "_worker_qualified", False)
    model = SimpleNamespace(
        parameters=lambda: (SimpleNamespace(device="cpu"),)
    )
    runner = SimpleNamespace(get_model=lambda: model)
    worker = SimpleNamespace(model_runner=runner)

    returned = _observe_worker_load(lambda _worker: "loaded", worker)

    assert returned == "loaded"
    assert rows(path) == [
        {
            "cuda_available_after": False,
            "cuda_available_before": False,
            "cuda_memory_allocated_after": 0,
            "cuda_memory_allocated_before": 0,
            "kind": "worker-qualified",
            "model_class": "SimpleNamespace",
            "model_runner_class": "SimpleNamespace",
            "parameter_devices": ["cpu"],
            "schema": ORACLE_OBSERVATION_SCHEMA,
            "worker_class": "SimpleNamespace",
        }
    ]


def test_vllm_cpu_select_captures_returned_ids_without_replacement(monkeypatch):
    captured = []
    capturer = SimpleNamespace(capture=lambda layer_id, ids: captured.append((layer_id, ids)))
    selected = object()
    weights = object()
    monkeypatch.setattr(oracle, "_active_dispatch_capturer", capturer)
    token = oracle._active_cpu_layer_id.set(7)
    try:
        result = oracle._observe_cpu_select(
            lambda *_args, **_kwargs: (weights, selected), object()
        )
    finally:
        oracle._active_cpu_layer_id.reset(token)

    assert result == (weights, selected)
    assert captured == [(7, selected)]


def test_vllm_0271_bind_routed_experts_capturer_allows_cpu_monolithic_only(
    monkeypatch,
):
    class FakeCPUFusedMOE:
        pass

    class FakeMoERunner:
        def __init__(self, quant_method):
            self._quant_method = quant_method

    fake_cpu_mod = SimpleNamespace(CPUFusedMOE=FakeCPUFusedMOE)
    fake_layer_mod = SimpleNamespace(MoERunner=FakeMoERunner)
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fused_moe",
        SimpleNamespace(cpu_fused_moe=fake_cpu_mod),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fused_moe.cpu_fused_moe",
        fake_cpu_mod,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fused_moe.layer",
        fake_layer_mod,
    )

    cpu_runner = SimpleNamespace(
        model=SimpleNamespace(
            modules=lambda: (
                FakeMoERunner(
                    SimpleNamespace(
                        is_monolithic=True, cpu_fused_moe=FakeCPUFusedMOE()
                    )
                ),
            )
        )
    )
    fallback_calls = []

    def original_bind(runner, capturer):
        fallback_calls.append((runner, capturer))
        raise ValueError("stock monolithic refusal")

    assert (
        oracle._observe_bind_routed_experts_capturer(
            original_bind, cpu_runner, "cap"
        )
        is None
    )
    assert fallback_calls == []

    non_cpu_runner = SimpleNamespace(
        model=SimpleNamespace(
            modules=lambda: (
                FakeMoERunner(
                    SimpleNamespace(is_monolithic=True, cpu_fused_moe=None)
                ),
            )
        )
    )
    with pytest.raises(ValueError, match="stock monolithic refusal"):
        oracle._observe_bind_routed_experts_capturer(
            original_bind, non_cpu_runner, "cap"
        )
    assert len(fallback_calls) == 1
