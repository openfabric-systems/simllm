"""Unit tests for SGL-16 strict-subset layer audit and multi-model oracle qualification."""

from __future__ import annotations

import base64
import json
import sys
import types
from array import array
from contextlib import contextmanager
from pathlib import Path

import pytest

from simllm.adapters.sglang.oracle import (
    ORACLE_LAYER_AUDIT_ENV,
    ORACLE_LOG_ENV,
    ORACLE_OBSERVATION_SCHEMA,
    _observe_capture_gate,
    _observe_capturer_create,
    _observe_remove_event,
    _observe_routed_capture,
)
from simllm.placement import (
    DeclaredExpertLayout,
    declared_sglang_manifest,
)
from simllm.preplay import (
    FrameworkOracleRequest,
    FrameworkTraceProvenance,
    PromptFormat,
    SamplingConfig,
    framework_runner,
    read_framework_preplay_trace,
)
from simllm.preplay.framework_runner import (
    _qualified_sglang_model_and_layers,
    _request_from_response,
    _routed_expert_ids,
    _sidecar_events,
)
from simllm.traffic import ExpertPlacementSnapshot


class _FakeTopK:
    def __init__(self, layer_id: int | None = None) -> None:
        self.layer_id = layer_id
        self.topk_config = object()


class _FakeFusedMoe:
    def __init__(self, layer_id: int) -> None:
        self.layer_id = layer_id


class _FakeCapturer:
    def __init__(self, num_layers: int) -> None:
        self.num_layers = num_layers


class _FakeSubsetMoeModel:
    """4-layer decoder model whose MoE blocks exist only on layers (1, 3)."""

    def __init__(self, *, direct_topk_layer_id: bool) -> None:
        self.routers: list[_FakeTopK] = []
        self._named: list[tuple[str, object]] = []
        for index in range(4):
            if index in (0, 2):
                self._named.append((f"model.layers.{index}.mlp", object()))
                continue
            router = _FakeTopK(layer_id=index if direct_topk_layer_id else None)
            experts = _FakeFusedMoe(index)
            prefix = f"model.layers.{index}.mlp"
            self._named.append((prefix, object()))
            self._named.append((f"{prefix}.topk", router))
            self._named.append((f"{prefix}.experts", experts))
            self.routers.append(router)

    def named_modules(self) -> list[tuple[str, object]]:
        return list(self._named)


@contextmanager
def _fake_sglang_topk(monkeypatch: pytest.MonkeyPatch):
    names = (
        "sglang",
        "sglang.srt",
        "sglang.srt.layers",
        "sglang.srt.layers.moe",
        "sglang.srt.layers.moe.topk",
    )
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["sglang.srt.layers.moe.topk"].TopK = _FakeTopK  # type: ignore[attr-defined]
    yield


def _read_rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(
    ("direct_topk_layer_id", "expected_source"),
    [
        (True, ["topk.layer_id"]),
        (False, ["sibling.layer_id"]),
    ],
)
def test_strict_subset_moe_layer_audit_tracks_moe_visit_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    direct_topk_layer_id: bool,
    expected_source: list[str],
) -> None:
    sidecar = tmp_path / "oracle.jsonl"
    monkeypatch.setenv(ORACLE_LOG_ENV, str(sidecar))
    monkeypatch.setenv(ORACLE_LAYER_AUDIT_ENV, "1")

    model = _FakeSubsetMoeModel(direct_topk_layer_id=direct_topk_layer_id)
    capturer = _FakeCapturer(4)
    with _fake_sglang_topk(monkeypatch):
        _observe_capturer_create(
            lambda **_kwargs: capturer,
            model=model,
            model_config=object(),
            num_tokens=32,
            max_running_requests=2,
            device="cpu",
        )

    selected = object()
    forwarded_labels: list[int] = []

    def gate_forward(_cfg: object, lid: int | None, _ids: object) -> None:
        assert lid is not None
        forwarded_labels.append(lid)
        _observe_routed_capture(lambda *_a: selected, capturer, lid, selected)

    for _token_step in range(3):
        for router in model.routers:
            _observe_capture_gate(
                gate_forward,
                router.topk_config,
                router.layer_id,
                selected,
            )

    assert forwarded_labels == [1, 3, 1, 3, 1, 3]
    rows = _read_rows(sidecar)
    assert rows[0] == {
        "kind": "dispatch-layer-qualified",
        "layer_count": 4,
        "layer_ids": [1, 3],
        "mapping": "framework-layer-id",
        "schema": ORACLE_OBSERVATION_SCHEMA,
        "selected_experts_unchanged": True,
        "source": expected_source,
    }
    audit_rows = [row for row in rows if row["kind"] == "dispatch-layer-agreement"]
    assert len(audit_rows) == 6
    assert all(row["agrees"] is True for row in audit_rows)
    assert [row["framework_layer_id"] for row in audit_rows] == [1, 3, 1, 3, 1, 3]
    assert [row["model_order_layer_id"] for row in audit_rows] == [1, 3, 1, 3, 1, 3]

    # Out-of-order capture on the next visit must fail closed.
    with pytest.raises(RuntimeError, match="disagrees with the replaced"):
        _observe_routed_capture(lambda *_a: selected, capturer, 3, selected)


def _encode_int32_buffer(flat_values: list[int]) -> str:
    arr = array("i", flat_values)
    if sys.byteorder != "little":
        arr.byteswap()
    return base64.b64encode(arr.tobytes()).decode("ascii")


def test_strict_subset_routed_expert_ids_extracts_moe_layers_and_rejects_dense_noise() -> None:
    # 2 forwarded tokens, 4 total decoder layers, top_k=2; layers (0, 2) are dense zeros.
    clean_flat = [
        0, 0,  5, 2,  0, 0,  7, 1,
        0, 0,  3, 6,  0, 0,  4, 0,
    ]
    response = {
        "output_ids": [101, 102],
        "text": "ok",
        "meta_info": {
            "cached_tokens": 0,
            "num_retractions": 0,
            "finish_reason": {"type": "length"},
            "routed_experts": _encode_int32_buffer(clean_flat),
        },
    }
    extracted = _routed_expert_ids(
        response,
        token_count=2,
        layer_count=4,
        top_k=2,
        moe_layer_indices=(1, 3),
    )
    assert extracted == (
        ((5, 2), (7, 1)),
        ((3, 6), (4, 0)),
    )

    provenance = FrameworkTraceProvenance(
        model_id="synthetic/qwen3-moe-subset",
        model_revision="0" * 40,
        model_class="Qwen3MoeForCausalLM",
        dtype="float32",
        tokenizer_sha256="a" * 64,
        sampling=SamplingConfig.greedy(),
        capture_host="test-host",
        runner="sglang-cpu",
        framework="sglang",
        framework_version="0.5.19",
        observed_source="bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3",
        authored_against_source="bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3",
        torch_version="2.6.0",
        device="cpu",
        torch_num_threads=8,
        engine_seed=173,
        eos_token_id=0,
        top_k=2,
        expert_count=8,
        moe_layer_indices=(1, 3),
        kv_page_size=1,
        kv_token_capacity=128,
        dispatch_layer_mapping="framework-layer-id",
    )
    req = FrameworkOracleRequest(
        request_id="r0",
        prompt_sha256="b" * 64,
        prompt_format=PromptFormat.TEXT,
        input_token_ids=(11,),
        max_new_tokens=2,
    )
    trace_req = _request_from_response(
        response,
        req,
        provenance,
        total_layer_count=4,
    )
    assert [row.layer_index for row in trace_req.prefill_dispatch[0].routing] == [1, 3]
    assert [row.expert_ids for row in trace_req.prefill_dispatch[0].routing] == [
        (5, 2),
        (7, 1),
    ]
    assert [row.expert_ids for row in trace_req.decode_dispatch[0].routing] == [
        (3, 6),
        (4, 0),
    ]

    # Non-zero contamination in dense layer 0 must fail closed.
    dirty_flat = list(clean_flat)
    dirty_flat[0] = 3
    dirty_response = {
        **response,
        "meta_info": {
            **response["meta_info"],
            "routed_experts": _encode_int32_buffer(dirty_flat),
        },
    }
    with pytest.raises(RuntimeError, match="non-MoE layer 0"):
        _routed_expert_ids(
            dirty_response,
            token_count=2,
            layer_count=4,
            top_k=2,
            moe_layer_indices=(1, 3),
        )


@pytest.mark.parametrize(
    ("model_class", "layer_ids"),
    [
        ("MixtralForCausalLM", [0, 1, 2, 3]),
        ("Qwen3MoeForCausalLM", [1, 3]),
        ("Glm4MoeForCausalLM", [2, 3]),
    ],
)
def test_sidecar_qualifies_mixtral_qwen3_and_glm4_subset_models(
    model_class: str,
    layer_ids: list[int],
) -> None:
    rows = [
        {"kind": "capture-storage-qualified", "device": "cpu", "pinned": False},
        {
            "kind": "dispatch-layer-qualified",
            "layer_ids": layer_ids,
            "mapping": "framework-layer-id",
            "selected_experts_unchanged": True,
        },
        {"kind": "capture-start", "request_ids": ["r0"]},
        {
            "kind": "worker-qualified",
            "worker_class": "TpModelWorker",
            "model_runner_class": "ModelRunner",
            "model_class": model_class,
            "parameter_devices": ["cpu"],
        },
        {
            "kind": "prefix-hit",
            "request_id": "r0",
            "framework_step": 0,
            "token_count": 0,
            "token_slot_ids": [],
        },
        {
            "kind": "allocation",
            "request_id": "r0",
            "framework_step": 0,
            "token_count": 4,
            "token_slot_ids": [1, 2, 3, 4],
        },
    ]
    events = _sidecar_events(rows, {"r0"})
    assert len(events) == 2
    qualified_class, qualified_layers = _qualified_sglang_model_and_layers(
        rows,
        total_layer_count=4,
    )
    assert qualified_class == model_class
    assert qualified_layers == tuple(layer_ids)


def test_declared_sglang_manifest_projects_strict_subset_moe_layers() -> None:
    manifest = declared_sglang_manifest(
        tp=4,
        pp=1,
        ep_size=4,
        nodes=4,
        gpus_per_node=1,
        experts=DeclaredExpertLayout(
            num_layers=4,
            moe_layers=(1, 3),
            num_experts=8,
        ),
    )
    snapshot = ExpertPlacementSnapshot.from_manifest(manifest, (0, 1, 2, 3))
    assert len(snapshot.expert_owners) == 16
    assert sorted({layer for layer, _, _ in snapshot.expert_owners}) == [1, 3]


def test_unified_tree_node_eviction_extracts_full_component_slots(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sidecar = tmp_path / "evict.jsonl"
    monkeypatch.setenv(ORACLE_LOG_ENV, str(sidecar))
    full_comp = types.SimpleNamespace(value=[11, 12, 13])
    unified_node = types.SimpleNamespace(component_data=[full_comp])
    marker = object()
    assert (
        _observe_remove_event(lambda *_a, **_kw: marker, object(), unified_node)
        is marker
    )
    rows = _read_rows(sidecar)
    assert rows == [
        {
            "framework_step": None,
            "kind": "eviction",
            "reason": "radix-capacity",
            "request_id": None,
            "schema": ORACLE_OBSERVATION_SCHEMA,
            "token_count": 3,
            "token_slot_ids": [11, 12, 13],
        }
    ]


def test_sglang_cpu_runner_reads_n_routed_experts_from_glm4_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "glm4_subset"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Glm4MoeForCausalLM"],
                "eos_token_id": 0,
                "first_k_dense_replace": 2,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "num_hidden_layers": 4,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "trace.jsonl"
    raw = tmp_path / "raw.json"
    sidecar = tmp_path / "sidecar.jsonl"

    class _FakeEngine:
        def __init__(self, **_kwargs: object) -> None:
            self.server_args = types.SimpleNamespace(page_size=1, max_total_tokens=32)
            sidecar.write_text(
                "\n".join(
                    json.dumps({"schema": ORACLE_OBSERVATION_SCHEMA, **row})
                    for row in (
                        {
                            "kind": "plugin-active",
                        },
                        {
                            "kind": "capture-storage-qualified",
                            "device": "cpu",
                            "pinned": False,
                        },
                        {
                            "kind": "dispatch-layer-qualified",
                            "layer_ids": [2, 3],
                            "mapping": "framework-layer-id",
                            "selected_experts_unchanged": True,
                        },
                    )
                )
                + "\n",
                encoding="utf-8",
            )

        def generate(self, **_kwargs: object) -> list[dict[str, object]]:
            with sidecar.open("a", encoding="utf-8") as handle:
                for row in (
                    {
                        "kind": "worker-qualified",
                        "worker_class": "TpModelWorker",
                        "model_runner_class": "ModelRunner",
                        "model_class": "Glm4MoeForCausalLM",
                        "parameter_devices": ["cpu"],
                    },
                    {
                        "kind": "prefix-hit",
                        "request_id": "r0",
                        "framework_step": 0,
                        "token_count": 0,
                        "token_slot_ids": [],
                    },
                    {
                        "kind": "allocation",
                        "request_id": "r0",
                        "framework_step": 0,
                        "token_count": 1,
                        "token_slot_ids": [1],
                    },
                ):
                    handle.write(
                        json.dumps({"schema": ORACLE_OBSERVATION_SCHEMA, **row}) + "\n"
                    )
            flat = [0, 0, 0, 0, 6, 1, 4, 2]
            return [
                {
                    "output_ids": [99],
                    "text": "x",
                    "meta_info": {
                        "id": "r0",
                        "cached_tokens": 0,
                        "num_retractions": 0,
                        "finish_reason": {"type": "length"},
                        "routed_experts": _encode_int32_buffer(flat),
                    },
                }
            ]

        def shutdown(self) -> None:
            return None

    fake_sglang = types.SimpleNamespace(Engine=_FakeEngine)
    fake_torch = types.SimpleNamespace(__version__="2.6.0")

    monkeypatch.delitem(sys.modules, "sglang", raising=False)
    monkeypatch.setattr(
        framework_runner.importlib,
        "import_module",
        lambda name: fake_sglang if name == "sglang" else fake_torch,
    )
    monkeypatch.setattr(
        framework_runner.importlib.metadata,
        "version",
        lambda _name: "0.5.19",
    )

    runner = framework_runner.SglangCpuRunner(
        model_id="synthetic/glm4-moe-subset",
        model_revision="0" * 40,
        model_path=model_dir,
        tokenizer_sha256="a" * 64,
        observed_source="bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3",
        authored_against_source="bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3",
    )
    req = FrameworkOracleRequest(
        request_id="r0",
        prompt_sha256="b" * 64,
        prompt_format=PromptFormat.TEXT,
        input_token_ids=(7,),
        max_new_tokens=1,
    )
    written = runner.capture(
        (req,),
        output,
        max_total_tokens=32,
        context_length=32,
        max_running_requests=1,
        observation_path=sidecar,
        raw_response_path=raw,
    )
    trace = read_framework_preplay_trace(written)
    assert trace.provenance.model_class == "Glm4MoeForCausalLM"
    assert trace.provenance.expert_count == 8
    assert trace.provenance.moe_layer_indices == (2, 3)
    assert [r.layer_index for r in trace.requests[0].prefill_dispatch[0].routing] == [2, 3]


