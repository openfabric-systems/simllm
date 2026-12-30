"""Pre-registered BRIDGE-2 study runner for examples/cosim_session_v1."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simllm.backends import (
    CompactDeviceServiceConfig,
    FlowSessionConfig,
    HtsimCosimBackend,
    HtsimCosimSessionConfig,
    HtsimCosimStepSink,
    HtsimPersistentStepSink,
    HtsimRequestMetricReducer,
    HtsimStepSink,
    HtsimStepSinkConfig,
    SerialStepLowerer,
    SerialStepLowererConfig,
    find_htsim_rnic,
)
from simllm.calibration.bindings import (
    DispatchSignature,
    DispatchTraitValueType,
    ImplementationSelector,
    ImplementationSelectorRule,
    RankDeviceAssignment,
    SelectedDeviceModel,
    TypedDispatchTrait,
)
from simllm.calibration.store import ObjectStore
from simllm.compute import ComputeProvider, DurationEstimate, HostInitiationModel, ModelDims
from simllm.compute.device_model import (
    BinaryImplementationRef,
    DeviceModel,
    DeviceModelAcceptanceStatus,
    DeviceModelLimits,
    DeviceModelTargetBasis,
    DeviceResourceAxis,
    DeviceResourceRegistry,
    DeviceResourceVector,
    DeviceServiceEntry,
    DeviceServiceEntryRecord,
    ExactRate,
    ResourceAxisClass,
    ResourceInteractionContract,
    ResourceServiceScope,
    ServiceEntryEvidence,
    ServiceEntrySourceSelection,
    ServiceEpochDefinition,
    ShapeAxis,
    ShapeSchema,
    ShapeVector,
)
from simllm.core import (
    COSIM_MAX_FRAME_BYTES,
    CollectiveWork,
    ComputeLevel,
    ComputeWork,
    CosimSessionClient,
    CosimSessionError,
    CosimSessionServer,
    ExecutionGraph,
    ExecutionOperation,
    OperationCorrelation,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    bookkeeping_ledger_to_json,
    decode_cosim_frame_body,
    read_cosim_frame,
    step_result_to_json,
    step_result_v3_to_json,
)

FREEZE_COMMIT = "635582b53f80abdb6c82620f9379d4b5cc9779a5"
EXPECTATIONS_JSON_SHA256 = "892234dde953a2c2312121246fd6ad0f2d2dfa9808fedcbae5137c56d74ab97f"
EXPECTATIONS_MD_SHA256 = "bba220a18d6a04c3516b3091c18ebfdf9a60ba1a2b9cd33248f7c9f551c4e1a6"
ANCHOR_COMMIT = "807b91c18e677a961630025a0cb31510c5585118"
DEFAULT_HARDWARE_SHA = "252f6a502fe8f0ced3b8848a924a03f27a53acaa9123eea4b692ef7e71c668ae"


class _DeclaredStepProvider(ComputeProvider):
    precision_compute_level = ComputeLevel.FIXED

    def __init__(self, duration_ps: int) -> None:
        self._duration_ps = duration_ps

    def estimate(self, kernel: Any, gpu: Any) -> DurationEstimate:
        return DurationEstimate(duration_ps=self._duration_ps, bound="declared")


def _lf_sha256(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _q_ps(rate_bps: int) -> int:
    return (4160 * 8 * 10**12) // rate_bps


def _flow_oracle_ps(payload_bytes: int, rate_bps: int) -> int:
    return (payload_bytes // 4096 + 1) * _q_ps(rate_bps) + 2_000_000


def _live_ideal_oracle_ps(batch: int, rate_bps: int) -> int:
    return 32_000_000 + 8 * _flow_oracle_ps(batch * 256, rate_bps)


def _live_physical_floor_ps(batch: int, rate_bps: int) -> int:
    return 32_000_000 + 8 * ((batch * 256 * 8 * 10**12) // rate_bps + 4_000_000)


def _build_compact_device_closure(store_dir: Path) -> CompactDeviceServiceConfig:
    store = ObjectStore(store_dir)
    sig = DispatchSignature(
        framework_id="vllm",
        framework_version="0.26.0",
        backend_id="cuda",
        backend_version="12.4",
        kernel_library_id="cublaslt",
        kernel_library_version="12.4",
        algorithm_policy_id="deterministic-v1",
        device_isa="sm_90a",
        numeric_traits=(
            TypedDispatchTrait("activation_dtype", DispatchTraitValueType.STRING, "fp16"),
        ),
        layout_traits=(
            TypedDispatchTrait("tensor_layout", DispatchTraitValueType.STRING, "row_major"),
        ),
    )
    sig_sha = store.write(sig.to_obj()).record_id
    impl_ref = BinaryImplementationRef(
        implementation_id="impl-bridge2-study-sm90a-v1",
        vendor_id="nvidia",
        device_isa="sm_90a",
        module_sha256="a" * 64,
        function_sha256=None,
        function_symbol="simllm_bridge2_study_fp16",
        backend_id="cublaslt",
        algorithm_id="gemm-v1",
        launch_formula_id="tokens-1d-v1",
    )
    selector = ImplementationSelector(
        selector_id="bridge2-study-selector-v1",
        device_kind_id="nvidia-gh200-sm90a",
        rules=(
            ImplementationSelectorRule(
                rule_id="rule-llm-step",
                kernel="llm_step",
                match_traits=(),
                semantic_key="compute:llm_step",
                shape_schema_id="tokens-v1",
                shape_config_keys=("new_tokens",),
                implementation_ref=impl_ref,
            ),
        ),
    )
    sel_sha = store.write(selector.to_obj()).record_id
    env_sha = store.write(
        {
            "schema": "simllm-operating-envelope-v1",
            "device_kind_id": "nvidia-gh200-sm90a",
            "envelope_id": "gh200-1ghz",
            "sm_clock_hz": 1_000_000_000,
        }
    ).record_id
    reg = DeviceResourceRegistry(
        device_kind_id="nvidia-gh200-sm90a",
        active_axis_ids=("sm-ctas", "sm-cycles"),
        axes=(
            DeviceResourceAxis(
                axis_id="sm-ctas",
                axis_class=ResourceAxisClass.RESIDENCY,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="ctas",
                clock_domain_id=None,
                capacity_source_id="cta-cap",
                rate=None,
                residency_capacity=128,
                exclusive_capacity=None,
            ),
            DeviceResourceAxis(
                axis_id="sm-cycles",
                axis_class=ResourceAxisClass.THROUGHPUT,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="cycles",
                clock_domain_id="sm-clock",
                capacity_source_id="sm-rate",
                rate=ExactRate(1_000, 1),
                residency_capacity=None,
                exclusive_capacity=None,
            ),
        ),
    )
    reg_sha = store.write(reg.to_obj()).record_id

    def vec(cyc: int) -> DeviceResourceVector:
        return DeviceResourceVector(
            registry_sha256=reg_sha,
            device_kind_id="nvidia-gh200-sm90a",
            values=(16, cyc),
            known=(True, True),
        )

    entries = tuple(
        DeviceServiceEntryRecord(
            service_entry_id=f"entry-tok-{tok:04d}",
            entry=DeviceServiceEntry(
                implementation_id=impl_ref.implementation_id,
                shape_vector=ShapeVector("tokens-v1", (tok,)),
                epochs=(ServiceEpochDefinition(vec(16_000_000), None),),
            ),
        )
        for tok in (16, 32)
    )
    evidences = tuple(
        ServiceEntryEvidence(
            service_entry_id=f"entry-tok-{tok:04d}",
            source_selection=ServiceEntrySourceSelection.SILICON,
            source_record_sha256s=("1" * 64,),
            residual_record_sha256="2" * 64,
            support_envelope_sha256="3" * 64,
            operating_envelope_sha256=env_sha,
            isolated_duration_ps=16_000_000,
            uncertainty_bound=ExactRate(0, 1),
        )
        for tok in (16, 32)
    )
    model = DeviceModel(
        device_model_id="gh200-bridge2-study-v1",
        device_kind_id="nvidia-gh200-sm90a",
        acceptance_status=DeviceModelAcceptanceStatus.VALIDATED,
        target_basis=DeviceModelTargetBasis.TARGET_SILICON,
        device_identity_sha256="4" * 64,
        operating_envelope_sha256=env_sha,
        support_envelope_sha256="3" * 64,
        evidence_manifest_sha256="5" * 64,
        fit_sha256="6" * 64,
        expectations_commit=ANCHOR_COMMIT,
        dispatch_signature_sha256s=(sig_sha,),
        shape_schemas=(ShapeSchema("tokens-v1", (ShapeAxis("new_tokens", "tokens", 1, 256),)),),
        implementation_selector_sha256=sel_sha,
        collective_stage_selector_sha256=None,
        resource_registry=reg,
        interaction_contract=ResourceInteractionContract("independent-resource-v1", ()),
        host_initiation_profile_sha256=None,
        service_entries=entries,
        service_entry_evidence=evidences,
        scalar_profile_table_sha256=None,
        gpu_spec_sha256=None,
        gpu_architecture_profile_sha256=None,
        gpu_device_config_sha256=None,
        validation_record_sha256="7" * 64,
        validation_summary_sha256="8" * 64,
        acceptance_bars_sha256="9" * 64,
        model_limits=DeviceModelLimits(2, 1, 4, 8, 2, 16),
    )
    model_sha = store.write(model.to_obj()).record_id
    return CompactDeviceServiceConfig(
        store=store,
        rank_device_assignments=(
            RankDeviceAssignment(0, "node-0:gpu-0"),
            RankDeviceAssignment(4, "node-1:gpu-0"),
        ),
        selected_device_models=(
            SelectedDeviceModel("node-0:gpu-0", "gh200-bridge2-study-v1", model_sha, sig_sha),
            SelectedDeviceModel("node-1:gpu-0", "gh200-bridge2-study-v1", model_sha, sig_sha),
        ),
    )


def _one_way_step_graph(
    *,
    step_index: int,
    released_at_ps: int,
    payload_bytes: int,
    compute_ps: int,
) -> tuple[StepRecord, ExecutionGraph]:
    phase = RequestPhase.PREFILL if step_index == 0 else RequestPhase.DECODE
    rec = StepRecord(
        step_index=step_index,
        virtual_time_ps=released_at_ps,
        scheduled=[ScheduledRequest("ret-0", phase, 1, context_length=step_index + 1)],
    )
    exec_id = f"ret-step-{step_index}"
    corr = OperationCorrelation(request_ids=("ret-0",), batch_id=exec_id, layer=0)
    c0 = ExecutionOperation(
        operation_id=f"{exec_id}:r0:compute",
        rank=0,
        logical_queue="cuda:0:compute",
        work=ComputeWork("ret_compute", (("tokens", 1),), 1024, 1024, compute_ps),
        correlation=corr,
    )
    c1 = ExecutionOperation(
        operation_id=f"{exec_id}:r1:compute",
        rank=1,
        logical_queue="cuda:1:compute",
        work=ComputeWork("ret_compute", (("tokens", 1),), 1024, 1024, compute_ps),
        correlation=corr,
    )
    xfer = ExecutionOperation(
        operation_id=f"{exec_id}:xfer-0-to-1",
        rank=0,
        logical_queue="cuda:0:nccl:ep",
        work=CollectiveWork(
            collective="all-to-allv",
            ranks=(0, 1),
            payload_bytes=0,
            algorithm_hint="pairwise",
            channel_hint="dispatch",
            pair_payload_bytes=((0, 1, payload_bytes),),
        ),
        depends_on=(c0.operation_id, c1.operation_id),
        correlation=corr,
    )
    graph = ExecutionGraph(
        execution_id=exec_id,
        step_index=step_index,
        released_at_ps=released_at_ps,
        operations=(c0, c1, xfer),
        completion_operation_ids=(xfer.operation_id,),
    )
    return rec, graph


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--htsim-binary", type=Path, default=None)
    parser.add_argument("--txt2bin", type=Path, default=None)
    parser.add_argument("--hardware-sha256", type=str, default=DEFAULT_HARDWARE_SHA)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)

    exp_json_path = HERE / "expectations.json"
    exp_md_path = HERE / "expectations.md"
    expectations = json.loads(exp_json_path.read_text(encoding="utf-8"))

    if args.check_only:
        print(
            json.dumps(
                {
                    "schema": "simllm-cosim-session-study-plan-v1",
                    "freeze_commit": FREEZE_COMMIT,
                    "expectations_json_sha256": _lf_sha256(exp_json_path),
                    "expectations_md_sha256": _lf_sha256(exp_md_path),
                    "rates_bps": expectations["rates_bps"],
                    "batches": expectations["batches"],
                    "artifacts_created": False,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.out.exists():
        raise SystemExit(f"refusing to overwrite existing study directory: {args.out}")

    binary = args.htsim_binary or find_htsim_rnic()
    if binary is None or not Path(binary).is_file():
        raise SystemExit("set --htsim-binary or SIMLLM_HTSIM_RNIC to htsim_rnic")
    binary = Path(binary).resolve()
    txt2bin = (
        Path(args.txt2bin).resolve()
        if args.txt2bin is not None
        else (binary.parent.parent / "txt2bin")
    )
    if not txt2bin.is_file():
        raise SystemExit(f"missing txt2bin executable: {txt2bin}")

    os.environ["SIMLLM_HTSIM_RNIC"] = str(binary)
    os.environ["SIMLLM_TXT2BIN"] = str(txt2bin)

    # Check git cleanliness and expectations ancestor.
    git_status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    is_ancestor = (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", FREEZE_COMMIT, "HEAD"],
            cwd=REPO_ROOT,
            check=False,
        ).returncode
        == 0
    )
    exp_json_sha = _lf_sha256(exp_json_path)
    exp_md_sha = _lf_sha256(exp_md_path)
    clean_and_frozen = (
        git_status == ""
        and is_ancestor
        and exp_json_sha == EXPECTATIONS_JSON_SHA256
        and exp_md_sha == EXPECTATIONS_MD_SHA256
    )

    args.out.mkdir(parents=True, exist_ok=False)
    dims = ModelDims(**expectations["live_model"])
    topo = expectations["live_topology"]
    tp_ranks = tuple(topo["tp_ranks"])
    rates = tuple(expectations["rates_bps"])
    batches = tuple(expectations["batches"])
    hw_sha = args.hardware_sha256

    lower_cfg = SerialStepLowererConfig(
        dims=dims,
        tp_ranks=tp_ranks,
        provider=_DeclaredStepProvider(int(topo["step_compute_ps"])),
        host_model=HostInitiationModel.ideal(),
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    single_child_ok = True
    framing_ok = True
    cursor_projection_ok = True
    provenance_v3_ok = True
    off_path_ok = True

    ideal_cells: dict[tuple[int, int], list[dict[str, Any]]] = {}
    oracle_rows: list[dict[str, Any]] = []
    physical_cells: dict[tuple[int, int], list[dict[str, Any]]] = {}

    # 1. Population 1 (Ideal rnic-nn) & Population 2a (Physical rnic-cn) over out-of-process
    #    simllm-cosim-session-v1 subprocess workers!
    for profile in ("rnic-nn", "rnic-cn"):
        for rate in rates:
            for batch in batches:
                cell_name = f"{profile}-R{rate}-B{batch}"
                cell_dir = args.out / cell_name
                cell_dir.mkdir(parents=True)
                arrivals = {f"r{i}": 0 for i in range(batch)}
                worker_cfg_path = cell_dir / "worker-config.json"
                worker_cfg_path.write_text(
                    json.dumps(
                        {
                            "session_id": cell_name,
                            "htsim_binary": str(binary),
                            "num_goal_ranks": int(topo["node_count"]),
                            "request_arrivals_ps": arrivals,
                            "flow_session": {
                                "profile": profile,
                                "node_count": int(topo["node_count"]),
                                "link_rate_bps": rate,
                                "effective_hardware_sha256": hw_sha,
                                "policy_context_token": int(topo["policy_context_token"]),
                                "seed": int(topo["seed"]),
                                "wall_timeout_s": 60.0,
                                "max_events": 1_000_000,
                                "simulation_budget_ps": 10_000_000_000,
                            },
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )

                client = CosimSessionClient(
                    session_id=cell_name,
                    expected_result_mode="compatibility-v2",
                    command=(
                        sys.executable,
                        "-m",
                        "simllm.backends.cosim_htsim",
                        "--config-json",
                        str(worker_cfg_path),
                    ),
                    env=env,
                )
                clock = VirtualClock(start_ps=0)
                cosim_sink = HtsimCosimStepSink(lower_cfg, client)
                cosim_sink.bind_clock(clock)

                # Reference per-step BACK-38 HtsimStepSink(flow_session=...) for rnic-nn comparison
                ref_sink: HtsimStepSink | None = None
                if profile == "rnic-nn":
                    ref_flow_cfg = FlowSessionConfig(
                        profile="rnic-nn",
                        node_count=int(topo["node_count"]),
                        link_rate_bps=rate,
                        effective_hardware_sha256=hw_sha,
                        policy_context_token=int(topo["policy_context_token"]),
                        seed=int(topo["seed"]),
                        simulation_budget_ps=10_000_000_000,
                    )
                    ref_sink = HtsimStepSink(
                        HtsimStepSinkConfig(
                            profile="rnic-nn",
                            tp_ranks=tp_ranks,
                            dims=dims,
                            workdir=cell_dir / "ref-per-step",
                            provider=_DeclaredStepProvider(int(topo["step_compute_ps"])),
                            host_model=HostInitiationModel.ideal(),
                            num_goal_ranks=int(topo["node_count"]),
                            linkspeed_bps=rate,
                            flow_session=ref_flow_cfg,
                        ),
                        request_metric_reducer=HtsimRequestMetricReducer(arrivals),
                    )

                step_rows: list[dict[str, Any]] = []
                with client:
                    for step_idx in range(int(topo["steps_per_session"])):
                        phase = RequestPhase.PREFILL if step_idx == 0 else RequestPhase.DECODE
                        rec = StepRecord(
                            step_index=step_idx,
                            virtual_time_ps=clock.now_ps,
                            scheduled=[
                                ScheduledRequest(
                                    f"r{i}", phase, 1, context_length=step_idx + 1
                                )
                                for i in range(batch)
                            ],
                        )
                        cosim_res = cosim_sink(rec)
                        outcome = cosim_sink.outcomes[-1]
                        cosim_json = step_result_to_json(cosim_res)

                        ref_match = True
                        if ref_sink is not None:
                            ref_res = ref_sink(rec)
                            assert ref_res is not None
                            ref_json = step_result_to_json(ref_res)
                            ref_match = cosim_json == ref_json

                        row_entry = {
                            "step_index": step_idx,
                            "step_latency_ps": cosim_res.step_latency_ps,
                            "completed_at_ps": cosim_res.completed_at_ps,
                            "quiescent": outcome.quiescent,
                            "quiesced_at_ps": outcome.quiesced_at_ps,
                            "starting_cursor": outcome.starting_cursor,
                            "ending_cursor": outcome.ending_cursor,
                            "matches_per_step_session_bytes": ref_match,
                            "ttft_ps": cosim_res.request_metrics[0].ttft_ps,
                            "tpot_ps": (
                                None
                                if cosim_res.request_metrics[0].tpot_ps is None
                                else str(cosim_res.request_metrics[0].tpot_ps)
                            ),
                        }
                        step_rows.append(row_entry)
                    close_ack = client.close()

                # Verify single persistent native child (48 contiguous native posts across 3 steps!)
                if (
                    close_ack.last_accepted_native_sequence != 48
                    or close_ack.authority_counters.get("native_posts") != 48
                ):
                    single_child_ok = False

                # Verify every wire frame in transcript obeys canonical JSON <= 1 MiB.
                for _, raw_frame in client.transcript:
                    (f_len,) = struct.unpack(">I", raw_frame[:4])
                    if not (0 < f_len <= COSIM_MAX_FRAME_BYTES) or len(raw_frame) != 4 + f_len:
                        framing_ok = False
                    decode_cosim_frame_body(raw_frame[4:])

                if (
                    step_rows[0]["starting_cursor"] != 0
                    or step_rows[1]["starting_cursor"] != step_rows[0]["ending_cursor"]
                    or step_rows[2]["starting_cursor"] != step_rows[1]["ending_cursor"]
                    or client.ledger_cursor != step_rows[2]["ending_cursor"]
                ):
                    cursor_projection_ok = False

                if profile == "rnic-nn":
                    ideal_cells[(rate, batch)] = step_rows
                    oracle_ps = _live_ideal_oracle_ps(batch, rate)
                    for sr in step_rows:
                        oracle_rows.append(
                            {
                                "cell": cell_name,
                                "step_index": sr["step_index"],
                                "oracle_ps": oracle_ps,
                                "observed_ps": sr["step_latency_ps"],
                                "residual_ps": sr["step_latency_ps"] - oracle_ps,
                                "matches_per_step_session_bytes": sr[
                                    "matches_per_step_session_bytes"
                                ],
                            }
                        )
                else:
                    physical_cells[(rate, batch)] = step_rows

    # 2. Population 2b: Cross-Step Unquiesced 1 MiB Background Contention (rnic-cn, 2 nodes).
    ret_spec = expectations["cross_step_retention"]
    retention_rows: list[dict[str, Any]] = []
    for rate in rates:
        for succ_bytes in ret_spec["successor_payloads_bytes"]:
            ret_name = f"retention-R{rate}-S{succ_bytes}"
            flow_cfg = FlowSessionConfig(
                profile="rnic-cn",
                node_count=2,
                link_rate_bps=rate,
                effective_hardware_sha256=hw_sha,
                policy_context_token=int(topo["policy_context_token"]),
                seed=1,
                simulation_budget_ps=1_000_000_000,
            )
            backend_ret = HtsimCosimBackend(
                HtsimCosimSessionConfig(
                    session_id=ret_name,
                    flow_session=flow_cfg,
                    htsim_binary=binary,
                )
            )
            server_ret = CosimSessionServer(backend_ret)
            client_ret = CosimSessionClient(
                session_id=ret_name,
                server=server_ret,
            )
            with client_ret:
                r0, g0 = _one_way_step_graph(
                    step_index=0,
                    released_at_ps=0,
                    payload_bytes=int(ret_spec["trigger_payload_bytes"]),
                    compute_ps=int(ret_spec["step_compute_ps"]),
                )
                out0 = client_ret.execute_step(
                    r0,
                    g0,
                    await_step_quiescence=False,
                    background_flows=(
                        {
                            "flow_id": "cross-step-bg-1mib",
                            "operation_id": "bg-1mib",
                            "source": 0,
                            "destination": 1,
                            "payload_bytes": int(ret_spec["background_payload_bytes"]),
                            "eligible_at_ps": int(ret_spec["step_compute_ps"]),
                        },
                    ),
                )
                r1, g1 = _one_way_step_graph(
                    step_index=1,
                    released_at_ps=out0.step_result.completed_at_ps,
                    payload_bytes=int(succ_bytes),
                    compute_ps=int(ret_spec["step_compute_ps"]),
                )
                out1 = client_ret.execute_step(r1, g1, await_step_quiescence=False)
                q_ret = client_ret.quiesce()
                close_ret = client_ret.close()

            # Diagnostic fresh-session reset arm at out0.step_result.completed_at_ps:
            backend_fresh = HtsimCosimBackend(
                HtsimCosimSessionConfig(
                    session_id=f"{ret_name}-fresh",
                    flow_session=flow_cfg,
                    htsim_binary=binary,
                )
            )
            server_fresh = CosimSessionServer(backend_fresh)
            client_fresh = CosimSessionClient(
                session_id=f"{ret_name}-fresh",
                server=server_fresh,
            )
            with client_fresh:
                rf, gf = _one_way_step_graph(
                    step_index=0,
                    released_at_ps=out0.step_result.completed_at_ps,
                    payload_bytes=int(succ_bytes),
                    compute_ps=int(ret_spec["step_compute_ps"]),
                )
                out_fresh = client_fresh.execute_step(rf, gf, await_step_quiescence=True)
                close_fresh = client_fresh.close()

            ret_sq_hwm = int(close_ret.authority_counters.get("max_sq_high_watermark", 0))
            fresh_sq_hwm = int(close_fresh.authority_counters.get("max_sq_high_watermark", 0))
            retention_rows.append(
                {
                    "name": ret_name,
                    "rate_bps": rate,
                    "successor_payload_bytes": succ_bytes,
                    "step0_completed_at_ps": out0.step_result.completed_at_ps,
                    "step0_quiescent": out0.quiescent,
                    "step0_quiesced_at_ps": out0.quiesced_at_ps,
                    "retained_step1_latency_ps": out1.step_result.step_latency_ps,
                    "fresh_step1_latency_ps": out_fresh.step_result.step_latency_ps,
                    "retained_step1_completed_at_ps": out1.step_result.completed_at_ps,
                    "session_quiesced_at_ps": q_ret.quiesced_at_ps,
                    "retained_sq_high_watermark": ret_sq_hwm,
                    "fresh_sq_high_watermark": fresh_sq_hwm,
                }
            )

    # 3. Population 3: Compact-Device simllm-run-provenance-v2 + simllm-step-result-v3.
    compact_rows: list[dict[str, Any]] = []
    for rate in rates:
        c_name = f"compact-v3-R{rate}"
        compact_cfg = _build_compact_device_closure(args.out / c_name / "store")
        flow_cfg = FlowSessionConfig(
            profile="rnic-nn",
            node_count=int(topo["node_count"]),
            link_rate_bps=rate,
            effective_hardware_sha256=hw_sha,
            policy_context_token=int(topo["policy_context_token"]),
            seed=1,
            simulation_budget_ps=10_000_000_000,
        )
        backend_c = HtsimCosimBackend(
            HtsimCosimSessionConfig(
                session_id=c_name,
                flow_session=flow_cfg,
                htsim_binary=binary,
                lowerer_config=lower_cfg,
                compact_device_config=compact_cfg,
            )
        )
        server_c = CosimSessionServer(backend_c)
        client_c = CosimSessionClient(
            session_id=c_name,
            expected_result_mode="compact-device-v3",
            server=server_c,
        )
        clock_c = VirtualClock(start_ps=0)
        sink_c = HtsimCosimStepSink(lower_cfg, client_c)
        sink_c.bind_clock(clock_c)
        prov_digests: list[str] = []
        with client_c:
            for step_idx in range(3):
                phase = RequestPhase.PREFILL if step_idx == 0 else RequestPhase.DECODE
                rec_c = StepRecord(
                    step_index=step_idx,
                    virtual_time_ps=clock_c.now_ps,
                    scheduled=[
                        ScheduledRequest(f"r{i}", phase, 1, context_length=step_idx + 1)
                        for i in range(16)
                    ],
                )
                res_c = sink_c(rec_c)
                out_c = sink_c.outcomes[-1]
                if out_c.provenance is None or res_c.run_provenance_ref is None:
                    provenance_v3_ok = False
                else:
                    v3_serialized = step_result_v3_to_json(
                        res_c, provenance=out_c.provenance
                    )
                    if v3_serialized["run_provenance_ref"]["sha256"] != res_c.run_provenance_ref.sha256:
                        provenance_v3_ok = False
                    prov_digests.append(res_c.run_provenance_ref.sha256)

        rx_kinds = [
            decode_cosim_frame_body(raw[4:])["kind"]
            for direction, raw in client_c.transcript
            if direction == "rx"
        ]
        expected_kinds = [
            "open_ack",
            "step_events",
            "step_provenance",
            "step_terminal",
            "step_events",
            "step_provenance",
            "step_terminal",
            "step_events",
            "step_provenance",
            "step_terminal",
            "close_ack",
        ]
        ledger_matches = bookkeeping_ledger_to_json(
            client_c.ledger
        ) == bookkeeping_ledger_to_json(server_c.ledger)
        if rx_kinds != expected_kinds or not ledger_matches:
            provenance_v3_ok = False
            cursor_projection_ok = False
        compact_rows.append(
            {
                "name": c_name,
                "rate_bps": rate,
                "provenance_sha256s": prov_digests,
                "ledger_entries": len(client_c.ledger.entries),
                "ledger_matches_server_byte_for_byte": ledger_matches,
                "wire_frame_kinds": rx_kinds,
            }
        )

    # 4. Population 4a: 8 Refusal Controls.
    refusal_verdicts: dict[str, bool] = {}
    ref_flow_cfg = FlowSessionConfig(
        profile="rnic-nn",
        node_count=8,
        link_rate_bps=400_000_000_000,
        effective_hardware_sha256=hw_sha,
        policy_context_token=9001,
        seed=1,
        simulation_budget_ps=10_000_000_000,
    )
    ref_backend = HtsimCosimBackend(
        HtsimCosimSessionConfig(
            session_id="refusal-probe",
            flow_session=ref_flow_cfg,
            htsim_binary=binary,
        )
    )
    ref_server = CosimSessionServer(ref_backend)
    ref_client = CosimSessionClient(session_id="refusal-probe", server=ref_server)
    ref_client.open()
    lowerer = SerialStepLowerer(lower_cfg)
    r0 = StepRecord(
        0,
        0,
        [
            ScheduledRequest(f"r{i}", RequestPhase.PREFILL, 1, context_length=1)
            for i in range(16)
        ],
    )
    g0 = lowerer.lower(r0)

    def _expect_refusal(fn: Any, expected_cursor: int) -> bool:
        try:
            fn()
        except CosimSessionError:
            return (
                ref_client.ledger_cursor == expected_cursor
                and ref_server.ledger_cursor == expected_cursor
            )
        return False

    refusal_verdicts["sequence_gap_loss_rejected_before_publish"] = _expect_refusal(
        lambda: ref_client.execute_step(r0, g0, sequence_override=2), 0
    )
    refusal_verdicts["bookkeeping_cursor_mismatch_rejected_before_publish"] = _expect_refusal(
        lambda: ref_client.execute_step(r0, g0, starting_cursor_override=3), 0
    )
    bad_idx = StepRecord(7, 0, r0.scheduled)
    refusal_verdicts["graph_step_index_mismatch_rejected_before_publish"] = _expect_refusal(
        lambda: ref_client.execute_step(bad_idx, g0), 0
    )
    bad_rel = StepRecord(0, 1000, r0.scheduled)
    refusal_verdicts["graph_release_time_mismatch_rejected_before_publish"] = _expect_refusal(
        lambda: ref_client.execute_step(bad_rel, g0), 0
    )
    out_ok = ref_client.execute_step(r0, g0)
    cur1 = ref_client.ledger_cursor
    r1 = StepRecord(
        1,
        out_ok.step_result.completed_at_ps,
        [
            ScheduledRequest(f"r{i}", RequestPhase.DECODE, 1, context_length=2)
            for i in range(16)
        ],
    )
    g1 = lowerer.lower(r1)
    refusal_verdicts["duplicate_sequence_rejected_before_publish"] = _expect_refusal(
        lambda: ref_client.execute_step(r1, g1, sequence_override=1), cur1
    )
    r1_reg = StepRecord(1, out_ok.step_result.completed_at_ps - 1, r1.scheduled)
    g1_reg = lowerer.lower(r1_reg)
    refusal_verdicts["timestamp_regression_rejected_before_publish"] = _expect_refusal(
        lambda: ref_client.execute_step(r1_reg, g1_reg), cur1
    )
    ref_client.close()

    # Tampered provenance digest control:
    t_compact = _build_compact_device_closure(args.out / "tamper-store")
    t_backend = HtsimCosimBackend(
        HtsimCosimSessionConfig(
            session_id="tamper-probe",
            flow_session=ref_flow_cfg,
            htsim_binary=binary,
            lowerer_config=lower_cfg,
            compact_device_config=t_compact,
        )
    )
    t_server = CosimSessionServer(t_backend)
    orig_h = t_server.handle_request

    def _corrupt_prov(req: Any) -> list[dict[str, Any]]:
        frames = orig_h(req)
        for fr in frames:
            if fr.get("kind") == "step_provenance":
                fr["provenance_sha256"] = "f" * 64
        return frames

    t_client = CosimSessionClient(
        session_id="tamper-probe",
        expected_result_mode="compact-device-v3",
        server=t_server,
    )
    t_client.open()
    t_server.handle_request = _corrupt_prov  # type: ignore[method-assign]
    try:
        t_client.execute_step(r0, g0)
        refusal_verdicts["tampered_provenance_digest_rejected_by_client"] = False
    except CosimSessionError:
        refusal_verdicts["tampered_provenance_digest_rejected_by_client"] = (
            t_client.ledger_cursor == 0
        )
    t_client.abort()

    # Non-canonical & oversized frame control:
    frame_ok_1 = False
    frame_ok_2 = False
    try:
        decode_cosim_frame_body(b'{"verb": "open", "schema": "simllm-cosim-session-v1"}')
    except CosimSessionError:
        frame_ok_1 = True
    try:
        read_cosim_frame(io.BytesIO(struct.pack(">I", COSIM_MAX_FRAME_BYTES + 1) + b"{}"))
    except CosimSessionError:
        frame_ok_2 = True
    refusal_verdicts["noncanonical_or_oversized_frame_rejected"] = frame_ok_1 and frame_ok_2

    # 5. Population 4b: Diagnostic HtsimStepSink & BRIDGE-1 HtsimPersistentStepSink off-path identity.
    off_controls: list[dict[str, Any]] = []
    for off_prof in ("rnic-nn", "rnic-nn-fluid"):
        diag_cfg = HtsimStepSinkConfig(
            profile=off_prof,
            tp_ranks=tp_ranks,
            dims=dims,
            workdir=args.out / f"off-diag-{off_prof}",
            provider=_DeclaredStepProvider(int(topo["step_compute_ps"])),
            host_model=HostInitiationModel.ideal(),
            num_goal_ranks=8,
            linkspeed_bps=400_000_000_000,
        )
        prep_cfg = HtsimStepSinkConfig(
            profile=off_prof,
            tp_ranks=tp_ranks,
            dims=dims,
            workdir=args.out / f"off-prep-{off_prof}",
            provider=_DeclaredStepProvider(int(topo["step_compute_ps"])),
            host_model=HostInitiationModel.ideal(),
            num_goal_ranks=8,
            linkspeed_bps=400_000_000_000,
        )
        diag_sink = HtsimStepSink(diag_cfg)
        prep_sink = HtsimPersistentStepSink(prep_cfg, max_workers=2)
        prep_sink.prepare([r0])
        d_res = diag_sink(r0)
        p_res = prep_sink(r0)
        prep_sink.close()
        assert d_res is not None and p_res is not None
        same_bytes = step_result_to_json(d_res) == step_result_to_json(p_res)
        if not same_bytes:
            off_path_ok = False
        off_controls.append(
            {
                "profile": off_prof,
                "step_latency_ps": d_res.step_latency_ps,
                "diagnostic_equals_prepared_bytes": same_bytes,
            }
        )

    # Evaluate the 6 Fatal Guards and 6 Prospective Behavioral Relations.
    fatal_verdicts = {
        "clean_tracked_worktree_and_expectations_ancestor": clean_and_frozen,
        "single_persistent_native_child_across_all_session_steps": single_child_ok,
        "canonical_length_prefixed_json_framing_within_1mib": framing_ok,
        "exact_bookkeeping_cursor_continuity_and_authority_projection": cursor_projection_ok,
        "provenance_v2_precedes_terminal_v3_and_verifies_sha256": provenance_v3_ok,
        "identity_off_paths_preserve_accepted_bytes_and_timestamps": off_path_ok,
    }

    rel_1 = all(
        row["residual_ps"] == 0 and row["matches_per_step_session_bytes"]
        for row in oracle_rows
    )
    # Rate doubling halves wire serialization after removing 32 us compute + 8 * 2 us propagation = 48,000,000 ps.
    rel_2 = all(
        (ideal_cells[(200_000_000_000, b)][0]["step_latency_ps"] - 48_000_000)
        == 2 * (ideal_cells[(400_000_000_000, b)][0]["step_latency_ps"] - 48_000_000)
        for b in batches
    )
    # Batch doubling from 16 to 32 adds exact 8 * q_ps(rate).
    rel_3 = all(
        (ideal_cells[(r, 32)][0]["step_latency_ps"] - ideal_cells[(r, 16)][0]["step_latency_ps"])
        == 8 * _q_ps(r)
        for r in rates
    )
    rel_4 = all(
        sr["step_latency_ps"] >= _live_physical_floor_ps(b, r)
        and sr["step_latency_ps"] > ideal_cells[(r, b)][sr["step_index"]]["step_latency_ps"]
        and sr["quiesced_at_ps"] >= sr["completed_at_ps"]
        for r in rates
        for b in batches
        for sr in physical_cells[(r, b)]
    )
    rel_5 = all(
        (not row["step0_quiescent"])
        and row["step0_quiesced_at_ps"] is None
        and row["retained_step1_latency_ps"] > row["fresh_step1_latency_ps"]
        and row["retained_sq_high_watermark"] >= 2
        and row["fresh_sq_high_watermark"] == 1
        and row["session_quiesced_at_ps"] >= row["retained_step1_completed_at_ps"]
        for row in retention_rows
    )
    rel_6 = provenance_v3_ok and all(
        row["ledger_matches_server_byte_for_byte"] and row["ledger_entries"] > 0
        for row in compact_rows
    )

    relation_verdicts = {
        "ideal_rnic_nn_steps_match_closed_form_and_per_step_session_to_0_ps": rel_1,
        "ideal_bandwidth_doubling_halves_wire_serialization_term": rel_2,
        "ideal_batch_doubling_adds_exact_8q_ps": rel_3,
        "physical_rnic_cn_steps_exceed_additive_floor_and_matched_ideal": rel_4,
        "cross_step_inflight_background_leaves_step0_unquiesced_and_slows_step1_with_sq_hwm_ge_2": rel_5,
        "compact_device_v3_reconstructs_ledger_from_incremental_batches": rel_6,
    }

    overall_pass = (
        all(fatal_verdicts.values())
        and all(relation_verdicts.values())
        and all(refusal_verdicts.values())
    )

    summary = {
        "schema": "simllm-cosim-session-results-v1",
        "task_id": "BRIDGE-2",
        "status": "PASS" if overall_pass else "FAIL",
        "freeze_commit": FREEZE_COMMIT,
        "head_commit": head_commit,
        "expectations_json_sha256": exp_json_sha,
        "expectations_md_sha256": exp_md_sha,
        "htsim_binary_sha256": _lf_sha256(binary),
        "effective_hardware_sha256": hw_sha,
        "fatal_guards": fatal_verdicts,
        "prospective_relations": relation_verdicts,
        "refusal_controls": refusal_verdicts,
        "exact_oracle_rows": oracle_rows,
        "physical_cells": {
            f"R{r}_B{b}": rows for (r, b), rows in sorted(physical_cells.items())
        },
        "cross_step_retention_rows": retention_rows,
        "compact_device_v3_rows": compact_rows,
        "off_path_controls": off_controls,
    }
    results_path = args.out / "results.json"
    results_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "results_json": str(results_path),
                "results_sha256": _lf_sha256(results_path),
                "fatal_guards": fatal_verdicts,
                "prospective_relations": relation_verdicts,
                "refusal_controls": refusal_verdicts,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
