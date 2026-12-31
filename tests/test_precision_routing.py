"""Unit tests for CORE-44 workload and framework PrecisionConfig routing."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import pytest

from simllm.adapters.sglang.plugin import (
    install as install_sglang_plugin,
)
from simllm.adapters.sglang.plugin import (
    register as register_sglang_plugin,
)
from simllm.adapters.sglang.plugin import (
    selected_plugin_precision_levels,
)
from simllm.adapters.sglang.replay import SglReplayTokenSource
from simllm.adapters.sglang.worker import (
    SimModelRunnerStub,
    SimTpModelWorker,
    SimWorkerConfig,
)
from simllm.adapters.vllm.executor import SimExecutor, SimExecutorConfig
from simllm.adapters.vllm.worker import SimModelRunner, SimWorker
from simllm.backends import HtsimStepSinkConfig, LogGopsimStepSinkConfig
from simllm.backends.htsim_rnic import HtsimRnicConfig
from simllm.compute import ModelDims, ProfileTableProvider, RooflineProvider
from simllm.core import (
    CoarseDeviceRuntime,
    ComputeLevel,
    DependencyLevel,
    FrameworkLevel,
    LocalityLevel,
    NetworkLevel,
    RecordedStepSource,
    RequestBookkeeper,
    RequestOutcomeLevel,
    RequestPhase,
    RnicAuthorityMode,
    RnicHardwareLevel,
    ScheduledRequest,
    StepRecord,
    WorkloadLevel,
    framework_level_for_surface,
    observe_component_precision,
    precision_config_sha256,
    resolve_precision_config,
    resolve_precision_from_components,
    step_records_from_jsonl,
    workload_level_for_sources,
    write_step_records,
)
from simllm.placement import PlacementManifest, RankPlacement
from simllm.preplay import (
    RequestArrival,
    join_framework_arrivals,
    write_preplay_replay_run,
)
from simllm.workload import (
    FixedLengths,
    HashedTokenPrompts,
    LogNormalLengths,
    PoissonArrivals,
    TraceArrivals,
    TraceLengths,
    WorkloadSpec,
    realize_generation_requests,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_SCRIPT = REPO_ROOT / "examples/precision_routing_v1/run_study.py"

_DIMS = ModelDims(
    num_layers=2,
    hidden_size=64,
    intermediate_size=128,
    num_heads=4,
    num_kv_heads=4,
    head_size=16,
    vocab_size=256,
    dtype_bytes=2,
)


def _load_study_module():
    spec = importlib.util.spec_from_file_location("precision_routing_v1", STUDY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_workload_level_resolution_and_mixed_refusal(tmp_path: Path) -> None:
    arr_path = tmp_path / "arrivals.txt"
    arr_path.write_text("0.0\n0.1\n", encoding="utf-8")
    len_path = tmp_path / "lengths.txt"
    len_path.write_text("8\n16\n", encoding="utf-8")

    assert (
        workload_level_for_sources(
            TraceArrivals(arr_path), FixedLengths(8), FixedLengths(4)
        )
        is WorkloadLevel.FIXED_TRACE
    )
    assert (
        workload_level_for_sources(
            TraceArrivals(arr_path), TraceLengths(len_path), TraceLengths(len_path)
        )
        is WorkloadLevel.FIXED_TRACE
    )
    assert (
        workload_level_for_sources(
            PoissonArrivals(10.0, seed=1),
            LogNormalLengths(16.0, 0.5, seed=2),
            FixedLengths(4),
        )
        is WorkloadLevel.POISSON_ARRIVALS
    )

    with pytest.raises(
        ValueError,
        match="deterministic 'fixed-trace' arrivals cannot combine with sampled length distributions",
    ):
        workload_level_for_sources(
            TraceArrivals(arr_path),
            FixedLengths(8),
            LogNormalLengths(16.0, 0.5, seed=2),
        )

    class CustomArrivals:
        def times(self, n: int):
            return [0.0] * n

    spec = WorkloadSpec(
        arrivals=CustomArrivals(),
        prompt_lengths=FixedLengths(8),
        output_lengths=FixedLengths(4),
    )
    assert spec.workload_level is None
    assert spec.selected_precision_levels == {}


def test_workload_disagreement_refuses_before_advancing_rng(tmp_path: Path) -> None:
    arr = PoissonArrivals(rate_rps=20.0, seed=42)
    plen = LogNormalLengths(mean=16.0, sigma=0.4, seed=43)
    olen = LogNormalLengths(mean=8.0, sigma=0.3, seed=44)
    state_before = (
        arr._rng.bit_generator.state,
        plen._rng.bit_generator.state,
        olen._rng.bit_generator.state,
    )
    fixed_cfg = resolve_precision_config(workload=WorkloadLevel.FIXED_TRACE)
    with pytest.raises(
        ValueError,
        match="precision.workload='fixed-trace' conflicts with realize_generation_requests, which selects 'poisson-arrivals'",
    ):
        realize_generation_requests(
            ("r0", "r1"),
            arrivals=arr,
            prompt_lengths=plen,
            output_lengths=olen,
            prompt_builder=HashedTokenPrompts(vocab_size=512, seed=1),
            precision=fixed_cfg,
        )
    state_after = (
        arr._rng.bit_generator.state,
        plen._rng.bit_generator.state,
        olen._rng.bit_generator.state,
    )
    assert state_before == state_after


def test_framework_surfaces_and_recorded_step_source_refusal(tmp_path: Path) -> None:
    assert framework_level_for_surface(RecordedStepSource) is FrameworkLevel.RECORDED_STEPS
    assert framework_level_for_surface(SimExecutor) is FrameworkLevel.EXECUTOR_RPC
    assert framework_level_for_surface(SimWorker) is FrameworkLevel.MODEL_RUNNER
    assert framework_level_for_surface(SimModelRunner) is FrameworkLevel.MODEL_RUNNER
    assert framework_level_for_surface(SimTpModelWorker) is FrameworkLevel.MODEL_RUNNER
    assert framework_level_for_surface(SimModelRunnerStub) is FrameworkLevel.MODEL_RUNNER
    assert framework_level_for_surface(SimWorkerConfig) is FrameworkLevel.MODEL_RUNNER
    assert "precision_framework_level" not in dataclasses.asdict(SimWorkerConfig())

    missing_jsonl = tmp_path / "does-not-exist.jsonl"
    rpc_cfg = resolve_precision_config(framework=FrameworkLevel.EXECUTOR_RPC)
    with pytest.raises(
        ValueError,
        match="precision.framework='executor-rpc' conflicts with RecordedStepSource, which selects 'recorded-steps'",
    ):
        RecordedStepSource(missing_jsonl, precision=rpc_cfg)
    with pytest.raises(
        ValueError,
        match="precision.framework='executor-rpc' conflicts with step_records_from_jsonl, which selects 'recorded-steps'",
    ):
        step_records_from_jsonl(missing_jsonl, precision=rpc_cfg)

    rec = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                request_id="q0",
                phase=RequestPhase.PREFILL,
                num_new_tokens=4,
                context_length=4,
            )
        ],
    )
    written = write_step_records((rec,), tmp_path / "steps.jsonl")
    agreeing = resolve_precision_config(framework=FrameworkLevel.RECORDED_STEPS)
    assert list(RecordedStepSource(written, precision=agreeing)) == [rec]


def test_sglang_plugin_and_v2_replay_precision_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rpc_cfg = resolve_precision_config(framework=FrameworkLevel.EXECUTOR_RPC)
    with pytest.raises(
        ValueError,
        match="precision.framework='executor-rpc' conflicts with sglang.plugin, which selects 'model-runner'",
    ):
        install_sglang_plugin(precision=rpc_cfg)

    monkeypatch.setenv("SIMLLM_SGLANG_ENABLE", "1")
    monkeypatch.delenv("SIMLLM_SGLANG_ORACLE_CAPTURE", raising=False)
    with pytest.raises(
        ValueError,
        match="precision.framework='executor-rpc' conflicts with sglang.plugin, which selects 'model-runner'",
    ):
        register_sglang_plugin(precision=rpc_cfg)

    assert selected_plugin_precision_levels({"SIMLLM_SGLANG_ENABLE": "1"}) == {
        "framework": FrameworkLevel.MODEL_RUNNER
    }
    assert selected_plugin_precision_levels({"SIMLLM_SGLANG_ORACLE_CAPTURE": "1"}) == {
        "request_outcome": RequestOutcomeLevel.FRAMEWORK_CPU_ORACLE
    }

    fixture = (
        REPO_ROOT
        / "examples/sglang_composed_deployment_v1/fixtures/routing-trace.jsonl"
    )
    joined = join_framework_arrivals(
        (RequestArrival(request_id="p0", arrived_at_ps=0),),
        fixture,
        RequestBookkeeper(),
    )
    replay_path = write_preplay_replay_run(joined.run, tmp_path / "v2.json")
    source = SglReplayTokenSource.from_path(replay_path, max_context_len=256)
    assert source.precision_request_outcome_level is RequestOutcomeLevel.FRAMEWORK_CPU_ORACLE


def test_component_derivation_and_cross_component_conflicts(tmp_path: Path) -> None:
    arr_path = tmp_path / "arrivals.txt"
    arr_path.write_text("0.0\n0.05\n", encoding="utf-8")
    spec = WorkloadSpec(
        arrivals=PoissonArrivals(15.0, seed=7),
        prompt_lengths=FixedLengths(8),
        output_lengths=FixedLengths(4),
    )
    rnic_cfg = HtsimRnicConfig(
        goal_bin=tmp_path / "step.bin",
        profile="rnic-nn",
        linkspeed_bps=400_000_000_000,
    )
    runtime = CoarseDeviceRuntime(authority_mode=RnicAuthorityMode.BYPASS)
    manifest = PlacementManifest(
        ranks=[RankPlacement(0, "node-a", 0), RankPlacement(1, "node-b", 0)]
    )
    observed = observe_component_precision(
        spec,
        SimExecutor,
        SimExecutorConfig(replay_run_path="trace.json", observed_schedule="granite-dbo"),
        ProfileTableProvider({}),
        manifest,
        rnic_cfg,
        runtime,
    )
    assert observed == {
        "workload": WorkloadLevel.POISSON_ARRIVALS,
        "request_outcome": RequestOutcomeLevel.PREPLAY_ORACLE,
        "framework": FrameworkLevel.EXECUTOR_RPC,
        "compute": ComputeLevel.PROFILE_TABLE,
        "dependency": DependencyLevel.OBSERVED_FRAMEWORK_SCHEDULE,
        "locality": LocalityLevel.ANALYTIC_NVLINK,
        "network": NetworkLevel.PACKET_LEVEL,
        "rnic_hardware": RnicHardwareLevel.TIMING_NEUTRAL_BYPASS,
    }

    fixed_spec = WorkloadSpec(
        arrivals=TraceArrivals(arr_path),
        prompt_lengths=FixedLengths(8),
        output_lengths=FixedLengths(4),
    )
    t1 = resolve_precision_from_components(
        fixed_spec,
        RecordedStepSource(()),
        HtsimStepSinkConfig(
            profile="rnic-nn",
            tp_ranks=(0, 1),
            dims=_DIMS,
            workdir=tmp_path / "t1",
            provider=RooflineProvider(),
        ),
        type(
            "StubStructural",
            (),
            {
                "selected_precision_levels": {
                    "rnic_hardware": RnicHardwareLevel.COMPOSED_NATIVE
                }
            },
        )(),
    )
    assert (
        precision_config_sha256(t1)
        == "8e65df0c5296334800755254cb73c4c4f9cb2c090a2b8805a6409bdc3fbe7d45"
    )

    with pytest.raises(
        ValueError,
        match="component precision conflict on framework: RecordedStepSource selects 'recorded-steps', while SimWorker selects 'model-runner'",
    ):
        resolve_precision_from_components(RecordedStepSource(()), SimWorker)

    loggopsim_cfg = LogGopsimStepSinkConfig(
        tp_ranks=(0, 1),
        dims=_DIMS,
        workdir=tmp_path / "lg",
        latency_ns=50,
    )
    derived_sgl = resolve_precision_from_components(
        fixed_spec,
        SimWorkerConfig(),
        loggopsim_cfg,
        runtime,
    )
    assert derived_sgl.framework is FrameworkLevel.MODEL_RUNNER
    assert derived_sgl.network is NetworkLevel.LOGGOPSIM_IDEAL


def test_precision_routing_study_check_and_run(tmp_path: Path) -> None:
    study = _load_study_module()
    assert study.check_only()["status"] == "OK"
    out_dir = tmp_path / "precision-routing-run"
    summary = study.run_study(out_dir)
    assert summary["status"] == "PASS"
    assert summary["scored_refusals"] == "18/18"
    assert summary["exact_stamps"] == "4/4"
    assert summary["fatal_guards"] == "3/3"
