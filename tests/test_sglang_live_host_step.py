"""Unit tests for the SGL-26 live nonideal host step settlement and freeze."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.sglang_live_host_step_v1.run_study import (
    EXPECTATIONS_PATH,
    EXPECTATIONS_SHA256,
    _sha256,
    check_only,
)
from simllm.adapters.sglang.host import select_sglang_host_model
from simllm.adapters.sglang.worker import (
    SimTpModelWorker,
    SimWorkerConfig,
    _validate_host_model_selection,
)
from simllm.backends import HtsimStepSink, HtsimStepSinkConfig
from simllm.compute import GPU_ENVELOPES, ModelDims
from simllm.core import (
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    StepResult,
    VirtualClock,
)

REPOSITORY = Path(__file__).resolve().parents[1]
RUN_STUDY = REPOSITORY / "examples/sglang_live_host_step_v1/run_study.py"

DIMS = ModelDims(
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
    local_num_experts=4,
)


def _prefill_batch4_record() -> StepRecord:
    return StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                request_id=f"p{idx}",
                phase=RequestPhase.PREFILL,
                num_new_tokens=8,
                context_length=8,
                num_cached_tokens=0,
            )
            for idx in range(4)
        ],
        num_sampled=4,
        sampled_request_ids=["p0", "p1", "p2", "p3"],
    )


def _worker(selection, step_sink) -> SimpleNamespace:
    """What the settlement reads from a worker, with the options at their defaults."""
    config = SimWorkerConfig()
    return SimpleNamespace(
        dims=DIMS,
        compute_provider=selection.provider,
        sim_gpu=selection.gpu,
        host_model=selection.host_model,
        step_sink=step_sink,
        step_records=[],
        step_results=[],
        clock=VirtualClock(),
        sim_config=config,
        require_tp_shard_match=config.require_tp_shard_match,
        _layer_kv=None,
        _record_stream=None,
    )


def _settle(worker: SimpleNamespace, record: StepRecord, num_sampled: int) -> StepResult:
    """The worker's own settlement. It needs no SGLang, so CI runs the same code."""
    return SimTpModelWorker._settle(worker, record, num_sampled)  # type: ignore[arg-type]


def test_check_only_rederives_every_frozen_literal() -> None:
    assert _sha256(EXPECTATIONS_PATH) == EXPECTATIONS_SHA256
    document = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    check_only(document)

    completed = subprocess.run(
        [sys.executable, str(RUN_STUDY), "--check-only"],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "every frozen literal re-derives" in completed.stdout


@pytest.mark.parametrize(
    ("profile", "launch_count", "expected_ps"),
    [
        ("ideal", None, 99_144_000),
        ("turing-cuda-graph", 122, 99_148_000),
        ("turing-cuda-graph", 123, 99_545_000),
        ("turing-cuda-graph", 440, 356_095_000),
        ("turing-eager-host", 41, 99_148_000),
        ("turing-eager-host", 42, 99_299_000),
        ("turing-eager-host", 567, 1_340_533_000),
    ],
)
def test_noncollective_step_latency_ps_matches_serial_lowerer_enclosure(
    tmp_path: Path,
    profile: str,
    launch_count: int | None,
    expected_ps: int,
) -> None:
    selection = select_sglang_host_model(profile, launch_count=launch_count)
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            ep_ranks=None,
            dims=DIMS,
            workdir=tmp_path / profile / str(launch_count),
            **selection.sink_overrides(),
        )
    )
    record = _prefill_batch4_record()
    assert sink(record) is None
    assert sink.noncollective_step_latency_ps(record) == expected_ps


def test_single_rank_sink_and_nosink_settlement_agree_and_preserve_ideal(
    tmp_path: Path,
) -> None:
    record = _prefill_batch4_record()

    # Ideal preserves raw picosecond estimate_step_latency_ps on both None paths
    ideal = select_sglang_host_model("ideal")
    ideal_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            ep_ranks=None,
            dims=DIMS,
            workdir=tmp_path / "ideal",
            **ideal.sink_overrides(),
        )
    )
    for step_sink in (ideal_sink, None):
        res = _settle(_worker(ideal, step_sink), record, 4)
        assert res.step_latency_ps == 99_147_702

    # Calibrated profiles enclose identically across single-rank sink and sink-free
    for profile, count, expected_ps in (
        ("turing-cuda-graph", 122, 99_148_000),
        ("turing-cuda-graph", 123, 99_545_000),
        ("turing-cuda-graph", 440, 356_095_000),
        ("turing-eager-host", 567, 1_340_533_000),
    ):
        sel = select_sglang_host_model(profile, launch_count=count)
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0,),
                ep_ranks=None,
                dims=DIMS,
                workdir=tmp_path / f"{profile}-{count}",
                **sel.sink_overrides(),
            )
        )
        for step_sink in (sink, None):
            res = _settle(_worker(sel, step_sink), record, 4)
            assert res.step_latency_ps == expected_ps


def test_nonideal_settlement_refuses_mismatched_or_incomplete_sinks(
    tmp_path: Path,
) -> None:
    record = _prefill_batch4_record()
    g440 = select_sglang_host_model("turing-cuda-graph", launch_count=440)
    g123 = select_sglang_host_model("turing-cuda-graph", launch_count=123)

    with pytest.raises(ValueError, match="gtx1660-ti-sm75"):
        _validate_host_model_selection(g440.host_model, GPU_ENVELOPES["b100"], None)

    with pytest.raises(RuntimeError, match="host-model-aware step sink"):
        _validate_host_model_selection(g440.host_model, g440.gpu, lambda _r: None)

    sink_123 = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            ep_ranks=None,
            dims=DIMS,
            workdir=tmp_path / "mismatch",
            **g123.sink_overrides(),
        )
    )
    with pytest.raises(RuntimeError, match="same host model"):
        _validate_host_model_selection(g440.host_model, g440.gpu, sink_123)

    class _IncompleteSink:
        host_model = g440.host_model

        def __call__(self, _record: StepRecord) -> None:
            return None

    with pytest.raises(RuntimeError, match="noncollective_step_latency_ps"):
        _settle(_worker(g440, _IncompleteSink()), record, 4)
