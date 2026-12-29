"""Unit tests for the SGL-25 configure(dims=...) hook and geometry consistency checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simllm.adapters.sglang.worker import (
    SimWorkerConfig,
    _resolve_dims_override,
    _worker_model_dims,
    configure,
    reset_configuration,
)
from simllm.backends import HtsimStepSink, HtsimStepSinkConfig
from simllm.compute import ModelDims

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTATIONS_PATH = REPO_ROOT / "examples" / "sglang_control_geometry_v1" / "expectations.json"
EXPECTATIONS_SHA256 = "96cc4fa8c1a4fd5a6bb7eca5b0827613d6345018380a70998fc7d1b1417dcb30"


def _granite_dims(ep_world: int) -> ModelDims:
    return ModelDims(
        num_layers=24,
        hidden_size=1024,
        intermediate_size=512,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=49155,
        dtype_bytes=2,
        num_experts=32,
        top_k=8,
        moe_intermediate_size=512,
        local_num_experts=32 // ep_world,
    )


def test_configure_dims_hook_accumulates_and_resets_cleanly():
    reset_configuration()
    try:
        ep8 = _granite_dims(8)
        hooks = configure(dims=ep8)
        assert hooks.dims == ep8
        assert ep8.weight_bytes + ep8.lm_head_bytes == 553_654_272

        # Repeated configure calls with dims=None preserve the latched hook.
        hooks_after = configure(config=SimWorkerConfig(efficiency=0.7))
        assert hooks_after.dims == ep8

        cleared = reset_configuration()
        assert cleared.dims is None
    finally:
        reset_configuration()


def test_configure_rejects_non_model_dims_without_mutating_hooks():
    reset_configuration()
    try:
        ep8 = _granite_dims(8)
        configure(dims=ep8)
        with pytest.raises(TypeError, match="dims must be a ModelDims or None"):
            configure(dims="not-a-model-dims")  # type: ignore[arg-type]
        assert configure().dims == ep8
    finally:
        reset_configuration()


def test_resolve_dims_override_enforces_hook_config_and_sink_agreement(tmp_path: Path):
    ep8 = _granite_dims(8)
    ep4 = _granite_dims(4)
    assert ep8.weight_bytes + ep8.lm_head_bytes == 553_654_272
    assert ep4.weight_bytes + ep4.lm_head_bytes == 855_644_160

    # Hook alone, config alone, and agreeing hook + config all resolve cleanly.
    assert _resolve_dims_override(ep8, SimWorkerConfig(), None) == ep8
    assert (
        _resolve_dims_override(None, SimWorkerConfig(model_dims_override=ep8), None)
        == ep8
    )
    assert (
        _resolve_dims_override(ep8, SimWorkerConfig(model_dims_override=ep8), None)
        == ep8
    )

    # Disagreeing hook and SimWorkerConfig.model_dims_override refuse loudly.
    with pytest.raises(
        ValueError,
        match=r"configure\(dims=\.\.\.\) and SimWorkerConfig\.model_dims_override",
    ):
        _resolve_dims_override(ep8, SimWorkerConfig(model_dims_override=ep4), None)

    # HtsimStepSink exposes .dims; agreeing explicit dims pass, disagreeing refuse.
    stub_sink = SimpleNamespace(dims=ep8)
    assert _resolve_dims_override(ep8, SimWorkerConfig(), stub_sink) == ep8
    with pytest.raises(
        ValueError,
        match="adapter dims override and step sink must select the same ModelDims",
    ):
        _resolve_dims_override(ep4, SimWorkerConfig(), stub_sink)

    # Legacy callers with no explicit worker dims override remain accepted when a
    # step sink carries its own per-rank geometry.
    assert _resolve_dims_override(None, SimWorkerConfig(), stub_sink) is None

    # Verify HtsimStepSinkConfig/HtsimStepSink exposes .dims directly when binaries exist
    # or via config fallback on config-bearing objects.
    sink_cfg = HtsimStepSinkConfig(
        profile="rnic-nn-fluid",
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        dims=ep8,
        workdir=tmp_path / "sink",
    )
    assert hasattr(HtsimStepSink, "dims")
    config_only_sink = SimpleNamespace(config=sink_cfg)
    assert _resolve_dims_override(ep8, SimWorkerConfig(), config_only_sink) == ep8
    with pytest.raises(
        ValueError,
        match="adapter dims override and step sink must select the same ModelDims",
    ):
        _resolve_dims_override(ep4, SimWorkerConfig(), config_only_sink)


def test_worker_model_dims_prefers_explicit_dims_override_over_unsupported_ep():
    ep8 = _granite_dims(8)
    unsupported_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="deepseek_v3",
            architectures=["DeepseekV3ForCausalLM"],
        ),
        dtype=SimpleNamespace(itemsize=4),
    )
    assert (
        _worker_model_dims(
            SimWorkerConfig(),
            unsupported_model_config,
            1,
            moe_ep_size=8,
            moe_dp_size=1,
            ep_num_redundant_experts=0,
            dims_override=ep8,
        )
        is ep8
    )


def test_sgl25_frozen_expectations_artifact_is_intact():
    raw = EXPECTATIONS_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTATIONS_SHA256
    payload = json.loads(raw.decode("utf-8"))
    assert payload["schema"] == "simllm-sglang-control-geometry-expectations-v1"
    assert payload["task_id"] == "SGL-25"
    assert payload["geometries"]["ep8_per_rank"]["resident_weight_bytes"] == 553_654_272
    assert payload["geometries"]["ep4_per_rank"]["resident_weight_bytes"] == 855_644_160
    assert (
        payload["geometries"]["unoverridden_reader_fallback"]["resident_weight_bytes"]
        == 5_335_166_976
    )
    for rel_path, expected_sha in payload["preserved_end_to_end_v1_files"].items():
        observed_sha = hashlib.sha256(
            (REPO_ROOT / rel_path).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        assert observed_sha == expected_sha
