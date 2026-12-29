"""Pre-registered CORE-44 study: workload and framework PrecisionConfig routing."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"

DIMS_KWARGS = {
    "num_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 4,
    "num_kv_heads": 4,
    "head_size": 16,
    "vocab_size": 256,
    "dtype_bytes": 2,
}
LINKSPEED_BPS = 400_000_000_000


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_only() -> dict[str, Any]:
    """Verify frozen expectations using standard-library JSON and SHA-256 only."""

    exp = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    if exp.get("schema") != "simllm-precision-routing-expectations-v1":
        raise ValueError("unexpected expectations schema")
    locks = exp["compatibility_locks"]
    empty_step = {
        "finished_request_ids": [],
        "preempted_request_ids": [],
        "scheduled": [],
        "schema": "atlahs-closed-loop-step-v1",
        "step_index": 0,
        "virtual_time_ps": 0,
    }
    empty_bytes = _canonical(empty_step) + b"\n"
    if len(empty_bytes) != locks["canonical_empty_step_bytes"]:
        raise AssertionError("canonical empty step byte count mismatch")
    if _sha256(empty_bytes) != locks["canonical_empty_step_sha256"]:
        raise AssertionError("canonical empty step SHA-256 mismatch")

    for row in exp["component_derived_stamps"]:
        prec = row["expected_precision"]
        prec_bytes = _canonical(prec)
        prec_sha = _sha256(prec_bytes)
        if prec_sha != row["expected_precision_sha256"]:
            raise AssertionError(f"{row['cell_id']}: precision_sha256 mismatch")
        prov = {
            "precision": prec,
            "precision_sha256": prec_sha,
            "schema": "simllm-run-provenance-v1",
            "source_schema": "atlahs-closed-loop-step-v1",
            "source_sha256": locks["canonical_empty_step_sha256"],
        }
        prov_bytes = _canonical(prov) + b"\n"
        if len(prov_bytes) != row["expected_provenance_bytes"]:
            raise AssertionError(f"{row['cell_id']}: provenance byte length mismatch")
        if _sha256(prov_bytes) != row["expected_provenance_sha256"]:
            raise AssertionError(f"{row['cell_id']}: provenance_sha256 mismatch")

    work_refusals = [
        r for r in exp["workload_combination_matrix"] if r["expected_outcome"] == "refuse"
    ]
    if len(work_refusals) != 3:
        raise AssertionError("expected 3 workload combination refusals")
    fw_refusals = [
        r for r in exp["framework_entry_matrix"] if r["expected_outcome"] == "refuse"
    ]
    if len(fw_refusals) != 8:
        raise AssertionError("expected 8 framework off-diagonal refusals")
    if len(exp["workload_disagreement_matrix"]) != 4:
        raise AssertionError("expected 4 workload disagreement refusals")
    return {
        "checked_component_stamps": len(exp["component_derived_stamps"]),
        "checked_refusals": len(work_refusals)
        + len(fw_refusals)
        + len(exp["workload_disagreement_matrix"])
        + 3,
        "status": "OK",
    }


def _assert_outside_repo(run_dir: Path) -> None:
    resolved = run_dir.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
    except ValueError:
        return
    raise ValueError(
        f"run_dir {resolved} must lie outside repository root {REPO_ROOT}"
    )


def _capture_call(fn: Any) -> dict[str, Any]:
    try:
        value = fn()
    except Exception as exc:  # noqa: BLE001 - raw exception capture before scoring
        return {
            "message": str(exc),
            "raised": type(exc).__name__,
            "value": None,
        }
    return {
        "message": None,
        "raised": None,
        "value": value,
    }


def run_study(run_dir: Path) -> dict[str, Any]:
    check_only()
    _assert_outside_repo(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    exp = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))

    import os

    from simllm.adapters.sglang.plugin import selected_plugin_precision_levels
    from simllm.adapters.sglang.replay import SglReplayTokenSource
    from simllm.adapters.sglang.worker import SimTpModelWorker, SimWorkerConfig
    from simllm.adapters.vllm.executor import SimExecutor, SimExecutorConfig
    from simllm.adapters.vllm.worker import SimModelRunner, SimWorker
    from simllm.backends import (
        HtsimStepSink,
        HtsimStepSinkConfig,
        LogGopsimStepSinkConfig,
    )
    from simllm.backends.htsim_rnic import HtsimRnicConfig, build_htsim_rnic_command
    from simllm.backends.rnic_records import (
        BypassArtifacts,
        assert_bypass_artifact_identity,
        canonical_bypass_parameters,
    )
    from simllm.compute import ModelDims, ProfileTableProvider, RooflineProvider
    from simllm.core import (
        STEP_SCHEMA,
        CoarseDeviceRuntime,
        FrameworkLevel,
        PrecisionConfig,
        RecordedStepSource,
        RequestBookkeeper,
        RequestPhase,
        RnicAuthorityMode,
        ScheduledRequest,
        StepRecord,
        WorkloadLevel,
        framework_level_for_surface,
        precision_config_sha256,
        precision_config_to_json,
        resolve_precision_config,
        resolve_precision_from_components,
        run_provenance_to_bytes,
        step_record_to_json,
        step_records_from_jsonl,
        step_result_to_json,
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

    fixtures_dir = run_dir / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    trace_arrivals_path = fixtures_dir / "arrivals.txt"
    trace_arrivals_path.write_text("0.0\n0.01\n0.02\n0.05\n", encoding="utf-8")
    trace_lengths_path = fixtures_dir / "lengths.txt"
    trace_lengths_path.write_text("8\n12\n16\n20\n", encoding="utf-8")

    class _UndeclaredArrivals:
        def times(self, n: int) -> list[float]:
            return [0.01 * idx for idx in range(n)]

    class _UndeclaredLengths:
        def sample(self, n: int) -> list[int]:
            return [8 for _ in range(n)]

    class _StubNativeSession:
        @property
        def authority_name(self) -> str:
            return "stub-native-rnic"

        def begin_transaction(self) -> Any:
            raise AssertionError("stub native session should never execute")

    def _make_arrival(name: str) -> Any:
        if name == "TraceArrivals":
            return TraceArrivals(trace_arrivals_path)
        if name == "PoissonArrivals":
            return PoissonArrivals(rate_rps=25.0, seed=17)
        if name == "UndeclaredArrivals":
            return _UndeclaredArrivals()
        raise ValueError(f"unknown arrival source {name!r}")

    def _make_length(name: str) -> Any:
        if name == "FixedLengths":
            return FixedLengths(8)
        if name == "TraceLengths":
            return TraceLengths(trace_lengths_path)
        if name == "LogNormalLengths":
            return LogNormalLengths(mean=16.0, sigma=0.5, seed=23)
        if name == "UndeclaredLengths":
            return _UndeclaredLengths()
        raise ValueError(f"unknown length source {name!r}")

    # ------------------------------------------------------------------
    # Stage 1: Raw observations for scored genuine-risk refusals FIRST
    # ------------------------------------------------------------------
    r_work_mix_rows: list[dict[str, Any]] = []
    legal_workload_rows: list[dict[str, Any]] = []
    for row in exp["workload_combination_matrix"]:
        outcome = _capture_call(
            lambda r=row: WorkloadSpec(
                arrivals=_make_arrival(r["arrival_source"]),
                prompt_lengths=_make_length(r["prompt_length_source"]),
                output_lengths=_make_length(r["output_length_source"]),
            )
        )
        observed_level = (
            None
            if outcome["value"] is None or outcome["value"].workload_level is None
            else outcome["value"].workload_level.value
        )
        entry = {
            "arrival_source": row["arrival_source"],
            "expected_diagnostic": row["expected_diagnostic"],
            "expected_level": row["expected_level"],
            "expected_outcome": row["expected_outcome"],
            "observed_level": observed_level,
            "observed_message": outcome["message"],
            "observed_raised": outcome["raised"],
            "output_length_source": row["output_length_source"],
            "prompt_length_source": row["prompt_length_source"],
        }
        if row["expected_outcome"] == "refuse":
            entry["passed"] = (
                outcome["raised"] == "ValueError"
                and outcome["message"] == row["expected_diagnostic"]
            )
            r_work_mix_rows.append(entry)
        else:
            entry["passed"] = (
                outcome["raised"] is None and observed_level == row["expected_level"]
            )
            legal_workload_rows.append(entry)

    r_seam_conflict_rows: list[dict[str, Any]] = []
    rng_preserved_on_refusal = True
    for row in exp["workload_disagreement_matrix"]:
        cfg = resolve_precision_config(
            workload=WorkloadLevel(row["configured_workload"])
        )
        if row["selected_workload"] == "fixed-trace":
            arr = TraceArrivals(trace_arrivals_path)
            plen: Any = FixedLengths(8)
            olen: Any = FixedLengths(4)
            before_state = None
        else:
            arr = PoissonArrivals(rate_rps=20.0, seed=91)
            plen = LogNormalLengths(mean=12.0, sigma=0.4, seed=92)
            olen = LogNormalLengths(mean=6.0, sigma=0.3, seed=93)
            before_state = (
                json.dumps(arr._rng.bit_generator.state, sort_keys=True),
                json.dumps(plen._rng.bit_generator.state, sort_keys=True),
                json.dumps(olen._rng.bit_generator.state, sort_keys=True),
            )
        if row["selection_source"] == "WorkloadSpec":
            outcome = _capture_call(
                lambda a=arr, pl=plen, ol=olen, p=cfg: WorkloadSpec(
                    arrivals=a,
                    prompt_lengths=pl,
                    output_lengths=ol,
                    precision=p,
                )
            )
        else:
            outcome = _capture_call(
                lambda a=arr, pl=plen, ol=olen, p=cfg: realize_generation_requests(
                    ("r0", "r1"),
                    arrivals=a,
                    prompt_lengths=pl,
                    output_lengths=ol,
                    prompt_builder=HashedTokenPrompts(vocab_size=1024, seed=5),
                    precision=p,
                )
            )
            if before_state is not None:
                after_state = (
                    json.dumps(arr._rng.bit_generator.state, sort_keys=True),
                    json.dumps(plen._rng.bit_generator.state, sort_keys=True),
                    json.dumps(olen._rng.bit_generator.state, sort_keys=True),
                )
                if before_state != after_state:
                    rng_preserved_on_refusal = False
        r_seam_conflict_rows.append(
            {
                "configured": row["configured_workload"],
                "expected_diagnostic": row["expected_diagnostic"],
                "observed_message": outcome["message"],
                "observed_raised": outcome["raised"],
                "passed": (
                    outcome["raised"] == "ValueError"
                    and outcome["message"] == row["expected_diagnostic"]
                ),
                "seam": "workload",
                "selected": row["selected_workload"],
                "selection_source": row["selection_source"],
            }
        )

    legal_framework_rows: list[dict[str, Any]] = []
    never_opened = run_dir / "never-opened-steps.jsonl"
    for row in exp["framework_entry_matrix"]:
        cfg = resolve_precision_config(
            framework=FrameworkLevel(row["configured_framework"])
        )
        sid = row["surface_id"]
        if sid == "recorded_step_source":
            target_source: Any = (
                never_opened
                if row["expected_outcome"] == "refuse"
                else (StepRecord(step_index=0, virtual_time_ps=0, scheduled=[]),)
            )
            outcome = _capture_call(
                lambda src=target_source, p=cfg: RecordedStepSource(
                    src, precision=p
                ).selected_precision_levels
            )
        elif sid == "vllm_executor_rpc":
            outcome = _capture_call(
                lambda p=cfg: SimExecutor.selected_framework_precision_levels(
                    SimExecutorConfig(), precision=p
                )
            )
        elif sid == "vllm_worker_skeleton":
            outcome = _capture_call(
                lambda p=cfg: SimWorker.selected_framework_precision_levels(
                    SimExecutorConfig(), precision=p
                )
            )
        elif sid == "sglang_worker_config":
            outcome = _capture_call(
                lambda p=cfg: SimWorkerConfig().selected_precision_levels(precision=p)
            )
        else:
            raise ValueError(f"unknown surface_id {sid!r}")

        if row["expected_outcome"] == "refuse":
            r_seam_conflict_rows.append(
                {
                    "configured": row["configured_framework"],
                    "expected_diagnostic": row["expected_diagnostic"],
                    "observed_message": outcome["message"],
                    "observed_raised": outcome["raised"],
                    "passed": (
                        outcome["raised"] == "ValueError"
                        and outcome["message"] == row["expected_diagnostic"]
                    ),
                    "seam": "framework",
                    "selected": row["selected_framework"],
                    "selection_source": row["selection_source"],
                }
            )
        else:
            obs_fw = (
                None
                if outcome["value"] is None
                else outcome["value"]["framework"].value
            )
            legal_framework_rows.append(
                {
                    "configured_framework": row["configured_framework"],
                    "observed_framework": obs_fw,
                    "observed_raised": outcome["raised"],
                    "passed": (
                        outcome["raised"] is None
                        and obs_fw == row["selected_framework"]
                    ),
                    "selection_source": row["selection_source"],
                    "surface_id": sid,
                }
            )

    dims = ModelDims(**DIMS_KWARGS)
    fixed_spec = WorkloadSpec(
        arrivals=TraceArrivals(trace_arrivals_path),
        prompt_lengths=FixedLengths(8),
        output_lengths=FixedLengths(4),
    )
    poisson_spec = WorkloadSpec(
        arrivals=PoissonArrivals(rate_rps=10.0, seed=3),
        prompt_lengths=LogNormalLengths(mean=16.0, sigma=0.5, seed=4),
        output_lengths=FixedLengths(4),
    )
    comp_conflict_specs = [
        (
            "CC1_dual_framework_surfaces",
            lambda: resolve_precision_from_components(
                RecordedStepSource(()),
                SimExecutor,
            ),
            "component precision conflict on framework: RecordedStepSource selects 'recorded-steps', while SimExecutor selects 'executor-rpc'",
        ),
        (
            "CC2_dual_workload_specs",
            lambda: resolve_precision_from_components(
                fixed_spec,
                poisson_spec,
            ),
            "component precision conflict on workload: WorkloadSpec selects 'fixed-trace', while WorkloadSpec selects 'poisson-arrivals'",
        ),
        (
            "CC3_fluid_sink_plus_structural_runtime",
            lambda: resolve_precision_from_components(
                HtsimStepSinkConfig(
                    profile="rnic-nn-fluid",
                    tp_ranks=(0, 1),
                    dims=dims,
                    workdir=run_dir / "never-created-fluid",
                ),
                CoarseDeviceRuntime(
                    authority_mode=RnicAuthorityMode.STRUCTURAL,
                    native_session=_StubNativeSession(),  # type: ignore[arg-type]
                ),
            ),
            "precision.rnic_hardware='composed-native' is incompatible with precision.network='rnic-nn-fluid'; select rnic_hardware='timing-neutral-bypass' or network='packet-level'",
        ),
    ]
    r_comp_conflict_rows: list[dict[str, Any]] = []
    for cid, fn, expected_msg in comp_conflict_specs:
        outcome = _capture_call(fn)
        r_comp_conflict_rows.append(
            {
                "conflict_id": cid,
                "expected_diagnostic": expected_msg,
                "observed_message": outcome["message"],
                "observed_raised": outcome["raised"],
                "passed": (
                    outcome["raised"] == "ValueError"
                    and outcome["message"] == expected_msg
                ),
            }
        )

    # ------------------------------------------------------------------
    # Stage 2: Exact-oracle component-derived PrecisionConfig & stamps
    # ------------------------------------------------------------------
    empty_record = StepRecord(step_index=0, virtual_time_ps=0, scheduled=[])
    empty_bytes = _canonical(step_record_to_json(empty_record)) + b"\n"
    manifest = PlacementManifest(
        ranks=[
            RankPlacement(0, "node-a", 0),
            RankPlacement(1, "node-a", 1),
            RankPlacement(2, "node-b", 0),
            RankPlacement(3, "node-b", 1),
        ]
    )
    v2_fixture = (
        REPO_ROOT
        / "examples/sglang_composed_deployment_v1/fixtures/routing-trace.jsonl"
    )
    joined_v2 = join_framework_arrivals(
        (RequestArrival(request_id="p0", arrived_at_ps=0),),
        v2_fixture,
        RequestBookkeeper(),
    )
    v2_replay_path = write_preplay_replay_run(
        joined_v2.run, fixtures_dir / "joined-v2.json"
    )
    v2_replay_source = SglReplayTokenSource.from_path(
        v2_replay_path, max_context_len=256
    )

    component_sets: dict[str, tuple[object, ...]] = {
        "T1_recorded_structural": (
            fixed_spec,
            RecordedStepSource((empty_record,)),
            HtsimStepSinkConfig(
                profile="rnic-nn",
                tp_ranks=(0, 1),
                dims=dims,
                workdir=run_dir / "t1-unused",
                provider=RooflineProvider(),
            ),
            CoarseDeviceRuntime(
                authority_mode=RnicAuthorityMode.STRUCTURAL,
                native_session=_StubNativeSession(),  # type: ignore[arg-type]
            ),
        ),
        "T2_vllm_executor_full": (
            poisson_spec,
            SimExecutor,
            SimExecutorConfig(
                replay_run_path="run.json",
                observed_schedule="granite-dbo",
            ),
            ProfileTableProvider({}),
            manifest,
            HtsimRnicConfig(
                goal_bin=run_dir / "t2-step.bin",
                profile="rnic-cn",
                linkspeed_bps=LINKSPEED_BPS,
            ),
            CoarseDeviceRuntime(authority_mode=RnicAuthorityMode.BYPASS),
        ),
        "T3_vllm_worker_fluid": (
            WorkloadSpec(
                arrivals=PoissonArrivals(rate_rps=15.0, seed=11),
                prompt_lengths=TraceLengths(trace_lengths_path),
                output_lengths=TraceLengths(trace_lengths_path),
            ),
            SimWorker,
            SimExecutorConfig(),
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0, 1),
                dims=dims,
                workdir=run_dir / "t3-unused",
            ),
            CoarseDeviceRuntime(authority_mode=RnicAuthorityMode.BYPASS),
        ),
        "T4_sglang_worker_loggopsim": (
            WorkloadSpec(
                arrivals=TraceArrivals(trace_arrivals_path),
                prompt_lengths=TraceLengths(trace_lengths_path),
                output_lengths=TraceLengths(trace_lengths_path),
            ),
            SimWorkerConfig(replay_run_path=str(v2_replay_path)),
            v2_replay_source,
            LogGopsimStepSinkConfig(
                tp_ranks=(0, 1),
                dims=dims,
                workdir=run_dir / "t4-unused",
                latency_ns=100,
            ),
            CoarseDeviceRuntime(authority_mode=RnicAuthorityMode.BYPASS),
        ),
    }

    exact_stamp_rows: list[dict[str, Any]] = []
    for expected in exp["component_derived_stamps"]:
        cid = expected["cell_id"]
        derived = resolve_precision_from_components(*component_sets[cid])
        derived_json = precision_config_to_json(derived)
        derived_sha = precision_config_sha256(derived)
        provenance = derived.stamp(
            source_schema=STEP_SCHEMA,
            source_sha256=_sha256(empty_bytes),
        )
        prov_bytes = run_provenance_to_bytes(provenance)
        prov_sha = _sha256(prov_bytes)
        passed = (
            derived_json == expected["expected_precision"]
            and derived_sha == expected["expected_precision_sha256"]
            and len(prov_bytes) == expected["expected_provenance_bytes"]
            and prov_sha == expected["expected_provenance_sha256"]
        )
        exact_stamp_rows.append(
            {
                "cell_id": cid,
                "observed_precision": derived_json,
                "observed_precision_sha256": derived_sha,
                "observed_provenance_bytes": len(prov_bytes),
                "observed_provenance_sha256": prov_sha,
                "passed": passed,
            }
        )

    # ------------------------------------------------------------------
    # Stage 3: Fatal structural and byte-compatibility guards (G1..G3)
    # ------------------------------------------------------------------
    fatal_findings: list[str] = []
    if not rng_preserved_on_refusal:
        fatal_findings.append("refused realize_generation_requests mutated RNG state")
    if never_opened.exists():
        fatal_findings.append("never_opened step path unexpectedly exists")
    if (run_dir / "never-created-fluid").exists():
        fatal_findings.append("refused fluid+structural workdir was created")

    if not all(row["passed"] for row in legal_workload_rows):
        fatal_findings.append("one or more legal workload combination cells failed")
    if not all(row["passed"] for row in legal_framework_rows):
        fatal_findings.append("one or more legal framework diagonal cells failed")

    # Surface declaration checks
    surface_checks = {
        "RecordedStepSource": framework_level_for_surface(RecordedStepSource)
        is FrameworkLevel.RECORDED_STEPS,
        "SimExecutor": framework_level_for_surface(SimExecutor)
        is FrameworkLevel.EXECUTOR_RPC,
        "SimWorker": framework_level_for_surface(SimWorker)
        is FrameworkLevel.MODEL_RUNNER,
        "SimModelRunner": framework_level_for_surface(SimModelRunner)
        is FrameworkLevel.MODEL_RUNNER,
        "SimTpModelWorker": framework_level_for_surface(SimTpModelWorker)
        is FrameworkLevel.MODEL_RUNNER,
        "SimWorkerConfig": framework_level_for_surface(SimWorkerConfig)
        is FrameworkLevel.MODEL_RUNNER,
        "undeclared": framework_level_for_surface(object()) is None,
    }
    if not all(surface_checks.values()):
        fatal_findings.append(f"framework surface declaration mismatch: {surface_checks}")

    plugin_checks = {
        "inactive": selected_plugin_precision_levels({}) == {},
        "sim_enabled": selected_plugin_precision_levels({"SIMLLM_SGLANG_ENABLE": "1"})
        == {"framework": FrameworkLevel.MODEL_RUNNER},
        "oracle_enabled": selected_plugin_precision_levels(
            {"SIMLLM_SGLANG_ORACLE_CAPTURE": "1"}
        )
        == {
            "request_outcome": v2_replay_source.precision_request_outcome_level,
        },
    }
    if not all(plugin_checks.values()):
        fatal_findings.append(f"sglang.plugin selection mismatch: {plugin_checks}")

    # Preserved SimExecutorConfig two-seam contract and SimWorkerConfig dataclass purity
    sim_exec_default = {
        k: v.value for k, v in SimExecutorConfig().selected_precision_levels().items()
    }
    if sim_exec_default != exp["compatibility_locks"]["sim_executor_config_default_seams"]:
        fatal_findings.append(
            f"SimExecutorConfig default seams moved: {sim_exec_default}"
        )
    if "precision_framework_level" in dataclasses.asdict(SimWorkerConfig()):
        fatal_findings.append(
            "precision_framework_level leaked into dataclasses.asdict(SimWorkerConfig)"
        )

    # Byte-identity of deterministic and seeded stochastic WorkloadSpec.realize
    prompt_builder = HashedTokenPrompts(vocab_size=2048, seed=19)
    req_ids = ("req-0", "req-1", "req-2", "req-3")
    direct_det = realize_generation_requests(
        req_ids,
        arrivals=TraceArrivals(trace_arrivals_path),
        prompt_lengths=TraceLengths(trace_lengths_path),
        output_lengths=FixedLengths(5),
        prompt_builder=prompt_builder,
    )
    spec_det_none = WorkloadSpec(
        arrivals=TraceArrivals(trace_arrivals_path),
        prompt_lengths=TraceLengths(trace_lengths_path),
        output_lengths=FixedLengths(5),
        prompt_builder=prompt_builder,
    ).realize(req_ids)
    spec_det_explicit = WorkloadSpec(
        arrivals=TraceArrivals(trace_arrivals_path),
        prompt_lengths=TraceLengths(trace_lengths_path),
        output_lengths=FixedLengths(5),
        prompt_builder=prompt_builder,
        precision=resolve_precision_config(workload=WorkloadLevel.FIXED_TRACE),
    ).realize(req_ids)
    if not (direct_det == spec_det_none == spec_det_explicit):
        fatal_findings.append("deterministic WorkloadSpec.realize diverged")

    direct_stoch = realize_generation_requests(
        req_ids,
        arrivals=PoissonArrivals(rate_rps=12.5, seed=77),
        prompt_lengths=LogNormalLengths(mean=24.0, sigma=0.45, seed=78),
        output_lengths=LogNormalLengths(mean=10.0, sigma=0.35, seed=79),
        prompt_builder=prompt_builder,
    )
    spec_stoch_explicit = WorkloadSpec(
        arrivals=PoissonArrivals(rate_rps=12.5, seed=77),
        prompt_lengths=LogNormalLengths(mean=24.0, sigma=0.45, seed=78),
        output_lengths=LogNormalLengths(mean=10.0, sigma=0.35, seed=79),
        prompt_builder=prompt_builder,
        precision=resolve_precision_config(workload=WorkloadLevel.POISSON_ARRIVALS),
    ).realize(req_ids)
    if direct_stoch != spec_stoch_explicit:
        fatal_findings.append("seeded stochastic WorkloadSpec.realize diverged")

    # Byte-identity of RecordedStepSource vs step_records_from_jsonl
    sample_record = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                request_id="req-0",
                phase=RequestPhase.PREFILL,
                num_new_tokens=8,
                num_cached_tokens=0,
                context_length=8,
            )
        ],
    )
    jsonl_path = write_step_records((sample_record,), fixtures_dir / "steps.jsonl")
    legacy_records = step_records_from_jsonl(jsonl_path)
    source_none = list(RecordedStepSource(jsonl_path))
    source_explicit = list(
        RecordedStepSource(
            jsonl_path,
            precision=resolve_precision_config(
                framework=FrameworkLevel.RECORDED_STEPS
            ),
        )
    )
    if not (legacy_records == source_none == source_explicit):
        fatal_findings.append("RecordedStepSource diverged from step_records_from_jsonl")
    if "precision" in step_record_to_json(sample_record):
        fatal_findings.append("precision leaked into StepRecord wire JSON")

    # BypassArtifacts byte-identity across HtsimStepSink with component-derived precision
    htsim_bin = os.environ.get("SIMLLM_HTSIM_RNIC")
    txt2bin_bin = os.environ.get("SIMLLM_TXT2BIN")
    bypass_identity_held = True
    if htsim_bin and txt2bin_bin:
        def _run_sink(workdir: Path, prec: PrecisionConfig | None) -> BypassArtifacts:
            cfg = HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0, 1),
                dims=dims,
                workdir=workdir,
                htsim_rnic=Path(htsim_bin),
                txt2bin=Path(txt2bin_bin),
                precision=prec,
            )
            sink = HtsimStepSink(cfg)
            res = sink(sample_record)
            goals = tuple(sorted(workdir.glob("step-*.goal")))
            argv = build_htsim_rnic_command(
                Path("htsim_rnic"),
                HtsimRnicConfig(
                    goal_bin=Path("step.bin"),
                    profile="rnic-nn-fluid",
                    linkspeed_bps=LINKSPEED_BPS,
                    precision=prec,
                ),
            )
            return BypassArtifacts(
                goal_text=b"".join(p.read_bytes() for p in goals),
                goal_binary=_canonical(
                    {
                        "artifact_names": [p.name for p in goals],
                        "step_record": step_record_to_json(sample_record),
                    }
                ),
                topology=_canonical(argv),
                profile="rnic-nn-fluid",
                seed=0,
                baseline_parameters=canonical_bypass_parameters(
                    {"linkspeed_bps": LINKSPEED_BPS, "tp_ranks": "0,1"}
                ),
                completion_csv=_canonical(
                    [
                        {
                            "makespan_ps": o.makespan_ps,
                            "num_flows": o.num_flows,
                            "step_index": o.step_index,
                        }
                        for o in sink.outcomes
                    ]
                ),
                canonical_completion=_canonical(
                    [
                        {
                            "compute_service_ps": o.compute_service_ps,
                            "step_index": o.step_index,
                        }
                        for o in sink.locality_outcomes
                    ]
                ),
                step_results=_canonical(
                    None if res is None else step_result_to_json(res)
                ),
                replay_summary=_canonical([p.name for p in goals]),
            )

        derived_sink_prec = resolve_precision_from_components(
            fixed_spec,
            RecordedStepSource((sample_record,)),
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0, 1),
                dims=dims,
                workdir=run_dir / "derive-only",
            ),
            CoarseDeviceRuntime(authority_mode=RnicAuthorityMode.BYPASS),
        )
        legacy_art = _run_sink(run_dir / "bypass-legacy", None)
        explicit_art = _run_sink(run_dir / "bypass-explicit", derived_sink_prec)
        try:
            assert_bypass_artifact_identity(legacy_art, explicit_art)
        except Exception as exc:  # noqa: BLE001
            bypass_identity_held = False
            fatal_findings.append(f"BypassArtifacts diverged: {exc}")
    else:
        # Without native binaries, verify GOAL plan and command argv byte-identity
        derived_sink_prec = resolve_precision_from_components(
            fixed_spec,
            RecordedStepSource((sample_record,)),
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0, 1),
                dims=dims,
                workdir=run_dir / "derive-only",
            ),
            CoarseDeviceRuntime(authority_mode=RnicAuthorityMode.BYPASS),
        )
        s_leg = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0, 1),
                dims=dims,
                workdir=run_dir / "plan-legacy",
            )
        )
        s_exp = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0, 1),
                dims=dims,
                workdir=run_dir / "plan-explicit",
                precision=derived_sink_prec,
            )
        )
        s_leg._plan_step(sample_record)
        s_exp._plan_step(sample_record)
        g_leg = [(p.name, p.read_bytes()) for p in sorted((run_dir / "plan-legacy").glob("*.goal"))]
        g_exp = [(p.name, p.read_bytes()) for p in sorted((run_dir / "plan-explicit").glob("*.goal"))]
        if g_leg != g_exp or not g_leg:
            bypass_identity_held = False
            fatal_findings.append("planned GOAL bytes diverged")

    all_exact = all(r["passed"] for r in exact_stamp_rows)
    if not all_exact:
        fatal_findings.append("one or more exact component-derived stamps mismatched")

    scored_rows = r_work_mix_rows + r_seam_conflict_rows + r_comp_conflict_rows
    scored_passed = sum(1 for r in scored_rows if r["passed"])
    scored_total = len(scored_rows)

    status = "VOID" if fatal_findings else ("PASS" if scored_passed == scored_total else "FAIL")
    payload = {
        "compatibility_checks": {
            "bypass_artifact_identity": bypass_identity_held,
            "deterministic_workload_realize_identical": direct_det == spec_det_explicit,
            "native_htsim_exercised": bool(htsim_bin and txt2bin_bin),
            "recorded_step_source_identical": legacy_records == source_explicit,
            "rng_preserved_on_refusal": rng_preserved_on_refusal,
            "sim_executor_config_default_seams": sim_exec_default,
            "stochastic_workload_realize_identical": direct_stoch == spec_stoch_explicit,
        },
        "exact_oracle": {
            "component_derived_stamps": {
                "evaluated": len(exact_stamp_rows),
                "passed": sum(1 for r in exact_stamp_rows if r["passed"]),
                "rows": exact_stamp_rows,
            },
            "status": "HELD" if all_exact else "FAILED",
        },
        "fatal_guards": {
            "evaluated": 3,
            "findings": fatal_findings,
            "held": 3 if not fatal_findings else 0,
            "legal_framework_cells": legal_framework_rows,
            "legal_workload_cells": legal_workload_rows,
            "status": "HELD" if not fatal_findings else "VOID",
        },
        "schema": "simllm-precision-routing-results-v1",
        "scored_refusals": {
            "R_COMP_CONFLICT": {
                "evaluated": len(r_comp_conflict_rows),
                "passed": sum(1 for r in r_comp_conflict_rows if r["passed"]),
                "rows": r_comp_conflict_rows,
            },
            "R_SEAM_CONFLICT": {
                "evaluated": len(r_seam_conflict_rows),
                "passed": sum(1 for r in r_seam_conflict_rows if r["passed"]),
                "rows": r_seam_conflict_rows,
            },
            "R_WORK_MIX": {
                "evaluated": len(r_work_mix_rows),
                "passed": sum(1 for r in r_work_mix_rows if r["passed"]),
                "rows": r_work_mix_rows,
            },
            "evaluated": scored_total,
            "passed": scored_passed,
        },
        "status": status,
        "study": "precision_routing_v1",
        "task": "CORE-44",
    }
    out_file = run_dir / "results.json"
    out_bytes = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    out_file.write_bytes(out_bytes)
    return {
        "exact_stamps": f"{sum(1 for r in exact_stamp_rows if r['passed'])}/{len(exact_stamp_rows)}",
        "fatal_guards": "3/3" if not fatal_findings else f"VOID ({len(fatal_findings)})",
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
        summary = check_only()
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.run_dir is None:
        parser.error("--run requires --run-dir")
    summary = run_study(args.run_dir)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
