"""Unit and integration tests for BRIDGE-2 online stateful co-simulator session."""

from __future__ import annotations

import io
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

from simllm.backends import (
    CompactDeviceServiceConfig,
    FlowSessionConfig,
    HtsimCosimBackend,
    HtsimCosimSessionConfig,
    HtsimCosimStepSink,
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
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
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
    COSIM_SESSION_SCHEMA,
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CollectiveWork,
    CompletionReducer,
    ComputeWork,
    CosimBackendExecution,
    CosimQuiesceResult,
    CosimSessionClient,
    CosimSessionError,
    CosimSessionServer,
    ExecutionGraph,
    ExecutionOperation,
    ExecutionResult,
    OperationCorrelation,
    RequestBookkeeper,
    RequestPhase,
    RunProvenanceRef,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    check_bookkeeping_projection,
    decode_cosim_frame_body,
    encode_cosim_frame,
    read_cosim_frame,
    with_run_provenance_ref,
)
from simllm.core.precision import (
    EXECUTION_GRAPH_SOURCE_SCHEMA,
    ComputeLevel,
    DependencyLevel,
    DeviceModelProvenanceEntry,
    FrameworkLevel,
    LocalityLevel,
    NetworkLevel,
    PrecisionConfig,
    ProvenanceAcceptanceStatus,
    ProvenanceTargetBasis,
    RequestOutcomeLevel,
    RnicHardwareLevel,
    RunProvenanceV2,
    WorkloadLevel,
    run_provenance_v2_sha256,
)

ANCHOR_COMMIT = "807b91c18e677a961630025a0cb31510c5585118"
HARDWARE_SHA = "252f6a502fe8f0ced3b8848a924a03f27a53acaa9123eea4b692ef7e71c668ae"


class _FixedProvider(ComputeProvider):
    precision_compute_level = ComputeLevel.FIXED

    def __init__(self, duration_ps: int = 32_000_000) -> None:
        self._duration_ps = duration_ps

    def estimate(self, kernel: Any, gpu: Any) -> DurationEstimate:
        return DurationEstimate(duration_ps=self._duration_ps, bound="declared")


def _dims() -> ModelDims:
    return ModelDims(
        num_layers=2,
        hidden_size=256,
        intermediate_size=1024,
        num_heads=4,
        num_kv_heads=4,
        head_size=64,
        vocab_size=1024,
        dtype_bytes=2,
    )


def _step_record(step_index: int, released_at_ps: int, batch: int = 4) -> StepRecord:
    phase = RequestPhase.PREFILL if step_index == 0 else RequestPhase.DECODE
    return StepRecord(
        step_index=step_index,
        virtual_time_ps=released_at_ps,
        scheduled=[
            ScheduledRequest(f"r{i}", phase, 1, context_length=step_index + 1)
            for i in range(batch)
        ],
    )


class _InMemoryCosimBackend:
    """Dependency-free retained CoarseDeviceRuntime backend for CI protocol testing."""

    def __init__(
        self,
        *,
        session_id: str = "inmem-cosim-0",
        result_mode: str = "compatibility-v2",
        simulate_unquiesced_first_step: bool = False,
    ) -> None:
        self.session_id = session_id
        self.backend_authority = "AtlahsWqeLedger"
        self.effective_hardware_sha256 = HARDWARE_SHA
        self.result_mode = result_mode
        self._unquiesced_first = simulate_unquiesced_first_step
        self._runtime = CoarseDeviceRuntime(CoarseDeviceProfile())
        self._clock = VirtualClock(start_ps=0)
        self._reducer = CompletionReducer(self._clock)
        self._pending_bg = False
        self._last_quiesced_ps = 0
        self._steps = 0

    def _dummy_provenance(self, graph: ExecutionGraph) -> RunProvenanceV2:
        prec = PrecisionConfig(
            workload=WorkloadLevel.FIXED_TRACE,
            request_outcome=RequestOutcomeLevel.FABRICATED,
            framework=FrameworkLevel.RECORDED_STEPS,
            compute=ComputeLevel.PROFILE_TABLE,
            dependency=DependencyLevel.SERIAL,
            locality=LocalityLevel.ALL_REMOTE,
            network=NetworkLevel.PACKET_LEVEL,
            rnic_hardware=RnicHardwareLevel.TIMING_NEUTRAL_BYPASS,
        )
        return RunProvenanceV2(
            source_schema=EXECUTION_GRAPH_SOURCE_SCHEMA,
            source_sha256="2" * 64,
            precision=prec,
            instance_graph_sha256="2" * 64,
            resolved_device_binding_closure_sha256="4" * 64,
            device_models=(
                DeviceModelProvenanceEntry(
                    device_instance_id="node-0:gpu-0",
                    device_model_id="ci-model-v1",
                    device_model_sha256="5" * 64,
                    acceptance_status=ProvenanceAcceptanceStatus.VALIDATED,
                    target_basis=ProvenanceTargetBasis.TARGET_SILICON,
                    operating_envelope_sha256="6" * 64,
                ),
            ),
        )

    def execute_step(
        self,
        *,
        sequence: int,
        record: StepRecord,
        graph: ExecutionGraph,
        bookkeeper: RequestBookkeeper,
        await_step_quiescence: bool,
        background_flows: Any = (),
    ) -> tuple[CosimBackendExecution, RequestBookkeeper]:
        self._clock.advance_to(record.virtual_time_ps)
        exec_res = self._runtime.execute(graph, bookkeeping=bookkeeper)
        assert self._runtime.last_report is not None
        step_res = self._reducer.reduce(rec := record, graph, exec_res, self._runtime.last_report)
        del rec
        self._steps += 1
        self._last_quiesced_ps = exec_res.completed_at_ps + 500_000

        if not await_step_quiescence and (self._unquiesced_first or bool(background_flows)):
            self._pending_bg = True
            quiescent = False
            q_at = None
            pending = (1,)
            exec_res = ExecutionResult(
                execution_id=exec_res.execution_id,
                completed_at_ps=exec_res.completed_at_ps,
                events=exec_res.events,
                quiesced_at_ps=None,
            )
        else:
            self._pending_bg = False
            quiescent = True
            q_at = exec_res.quiesced_at_ps
            pending = ()

        prov = None
        if self.result_mode == "compact-device-v3":
            prov = self._dummy_provenance(graph)
            step_res = with_run_provenance_ref(
                step_res,
                RunProvenanceRef(run_provenance_v2_sha256(prov)),
            )

        return (
            CosimBackendExecution(
                execution_result=exec_res,
                runtime_report=self._runtime.last_report,
                step_result=step_res,
                quiescent=quiescent,
                quiesced_at_ps=q_at,
                pending_native_sequences=pending,
                authority_counters={"steps": self._steps},
                provenance=prov,
            ),
            bookkeeper,
        )

    def quiesce(self) -> CosimQuiesceResult:
        self._pending_bg = False
        return CosimQuiesceResult(True, self._last_quiesced_ps, self._steps, {"steps": self._steps})

    def close(self) -> CosimQuiesceResult:
        self._pending_bg = False
        return CosimQuiesceResult(True, self._last_quiesced_ps, self._steps, {"steps": self._steps})

    def abort(self) -> None:
        self._pending_bg = False


def test_canonical_frame_codec_rejects_noncanonical_and_oversized_frames() -> None:
    valid = {"schema": COSIM_SESSION_SCHEMA, "verb": "quiesce", "ledger_cursor": 0}
    framed = encode_cosim_frame(valid)
    parsed, raw = read_cosim_frame(io.BytesIO(framed))
    assert parsed == valid and raw == framed

    # Non-canonical whitespace or unsorted keys must fail closed.
    bad_body = b'{"verb": "quiesce", "schema": "simllm-cosim-session-v1", "ledger_cursor": 0}'
    with pytest.raises(CosimSessionError, match="canonical"):
        decode_cosim_frame_body(bad_body)

    # Oversized header (> 1 MiB) must fail closed before reading payload.
    oversized = struct.pack(">I", COSIM_MAX_FRAME_BYTES + 1) + b"{}"
    with pytest.raises(CosimSessionError, match="outside"):
        read_cosim_frame(io.BytesIO(oversized))


def test_multistep_compatibility_v2_and_unquiesced_separation() -> None:
    lowerer = SerialStepLowerer(
        SerialStepLowererConfig(_dims(), (0, 1), provider=_FixedProvider(4_000_000))
    )
    backend = _InMemoryCosimBackend(simulate_unquiesced_first_step=True)
    server = CosimSessionServer(backend)
    client = CosimSessionClient(
        session_id="inmem-cosim-0",
        expected_result_mode="compatibility-v2",
        server=server,
    )
    with client:
        r0 = _step_record(0, 0)
        g0 = lowerer.lower(r0)
        out0 = client.execute_step(r0, g0, await_step_quiescence=False)
        assert not out0.quiescent
        assert out0.quiesced_at_ps is None
        assert out0.execution_result.quiesced_at_ps is None
        assert out0.pending_native_sequences == (1,)
        assert out0.starting_cursor == 0 and out0.ending_cursor > 0

        r1 = _step_record(1, out0.step_result.completed_at_ps)
        g1 = lowerer.lower(r1)
        out1 = client.execute_step(r1, g1, await_step_quiescence=True)
        assert out1.quiescent
        assert out1.quiesced_at_ps == out1.step_result.completed_at_ps
        assert out1.starting_cursor == out0.ending_cursor
        assert out1.ending_cursor > out1.starting_cursor

        q = client.quiesce()
        assert q.quiescent and q.quiesced_at_ps >= out1.step_result.completed_at_ps

    assert client.ledger == server.ledger
    check_bookkeeping_projection(
        client.ledger,
        g1,
        out1.execution_result,
        backend._runtime.last_report,
    )


def test_compact_device_v3_emits_provenance_before_terminal_and_rejects_tampering() -> None:
    lowerer = SerialStepLowerer(
        SerialStepLowererConfig(_dims(), (0, 1), provider=_FixedProvider(4_000_000))
    )
    backend = _InMemoryCosimBackend(result_mode="compact-device-v3")
    server = CosimSessionServer(backend)
    client = CosimSessionClient(
        session_id="inmem-cosim-0",
        expected_result_mode="compact-device-v3",
        server=server,
    )
    with client:
        r0 = _step_record(0, 0)
        g0 = lowerer.lower(r0)
        out0 = client.execute_step(r0, g0)
        assert out0.provenance is not None
        assert out0.step_result.run_provenance_ref is not None

        # Verify wire order: open_ack, then step_events -> step_provenance -> step_terminal.
        rx_kinds = [
            decode_cosim_frame_body(raw[4:])["kind"]
            for direction, raw in client.transcript
            if direction == "rx"
        ]
        assert rx_kinds == ["open_ack", "step_events", "step_provenance", "step_terminal"]

        # Tamper with provenance_sha256 in a synthetic server response and confirm client refusal!
        r1 = _step_record(1, out0.step_result.completed_at_ps)
        g1 = lowerer.lower(r1)
        orig_handle = server.handle_request

        def tampered_handle(req: Any) -> list[dict[str, Any]]:
            frames = orig_handle(req)
            for fr in frames:
                if fr.get("kind") == "step_provenance":
                    fr["provenance_sha256"] = "0" * 64
            return frames

        server.handle_request = tampered_handle  # type: ignore[method-assign]
        cursor_before = client.ledger_cursor
        with pytest.raises(CosimSessionError, match="digest|SHA-256|sha256"):
            client.execute_step(r1, g1)
        assert client.ledger_cursor == cursor_before
        client.abort()


def test_fail_closed_refusals_preserve_cursor_and_sequence() -> None:
    lowerer = SerialStepLowerer(
        SerialStepLowererConfig(_dims(), (0, 1), provider=_FixedProvider(4_000_000))
    )
    backend = _InMemoryCosimBackend()
    server = CosimSessionServer(backend)
    client = CosimSessionClient(session_id="inmem-cosim-0", server=server)
    client.open()

    r0 = _step_record(0, 0)
    g0 = lowerer.lower(r0)

    # 1. Sequence gap on step 1 (sending sequence=2 when 1 expected).
    with pytest.raises(CosimSessionError, match="gap"):
        client.execute_step(r0, g0, sequence_override=2)
    assert client.ledger_cursor == 0 and server.ledger_cursor == 0

    # 2. Bad starting_cursor on step 1.
    with pytest.raises(CosimSessionError, match="starting_cursor"):
        client.execute_step(r0, g0, starting_cursor_override=5)
    assert client.ledger_cursor == 0 and server.ledger_cursor == 0

    # 3. Graph vs StepRecord step_index mismatch.
    bad_idx_rec = _step_record(9, 0)
    with pytest.raises(CosimSessionError, match="step_index"):
        client.execute_step(bad_idx_rec, g0)
    assert client.ledger_cursor == 0

    # 4. Graph vs StepRecord release time mismatch.
    bad_time_rec = _step_record(0, 500)
    with pytest.raises(CosimSessionError, match="released_at_ps"):
        client.execute_step(bad_time_rec, g0)
    assert client.ledger_cursor == 0

    # Execute valid step 1.
    out0 = client.execute_step(r0, g0)
    saved_cursor = client.ledger_cursor
    assert saved_cursor > 0

    # 5. Duplicate sequence (re-sending sequence=1).
    r1 = _step_record(1, out0.step_result.completed_at_ps)
    g1 = lowerer.lower(r1)
    with pytest.raises(CosimSessionError, match="duplicate"):
        client.execute_step(r1, g1, sequence_override=1)
    assert client.ledger_cursor == saved_cursor and server.ledger_cursor == saved_cursor

    # 6. Timestamp regression (releasing step 1 before step 0 completed).
    r1_reg = _step_record(1, out0.step_result.completed_at_ps - 1)
    g1_reg = lowerer.lower(r1_reg)
    with pytest.raises(CosimSessionError, match="regression"):
        client.execute_step(r1_reg, g1_reg)
    assert client.ledger_cursor == saved_cursor and server.ledger_cursor == saved_cursor

    client.close()


def _build_compact_store_fixture(store_dir: Path) -> CompactDeviceServiceConfig:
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
        implementation_id="impl-bridge2-sm90a-v1",
        vendor_id="nvidia",
        device_isa="sm_90a",
        module_sha256="a" * 64,
        function_sha256=None,
        function_symbol="simllm_bridge2_fp16",
        backend_id="cublaslt",
        algorithm_id="gemm-v1",
        launch_formula_id="tokens-1d-v1",
    )
    selector = ImplementationSelector(
        selector_id="bridge2-selector-v1",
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
        for tok in (4, 16, 32)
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
        for tok in (4, 16, 32)
    )
    model = DeviceModel(
        device_model_id="gh200-bridge2-v1",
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
            SelectedDeviceModel("node-0:gpu-0", "gh200-bridge2-v1", model_sha, sig_sha),
            SelectedDeviceModel("node-1:gpu-0", "gh200-bridge2-v1", model_sha, sig_sha),
        ),
    )


def test_live_htsim_out_of_process_cosim_session_and_compact_v3(tmp_path: Path) -> None:
    binary = find_htsim_rnic()
    if binary is None:
        pytest.skip("live HTSIM cosim integration requires SIMLLM_HTSIM_RNIC")

    # 1. Out-of-process subprocess worker over stdio frames (rnic-nn, 8 nodes, 400G, batch 16).
    cfg_json = tmp_path / "worker-config.json"
    cfg_json.write_text(
        json.dumps(
            {
                "session_id": "live-subproc-0",
                "htsim_binary": str(binary),
                "num_goal_ranks": 8,
                "request_arrivals_ps": {f"r{i}": 0 for i in range(16)},
                "flow_session": {
                    "profile": "rnic-nn",
                    "node_count": 8,
                    "link_rate_bps": 400_000_000_000,
                    "effective_hardware_sha256": HARDWARE_SHA,
                    "policy_context_token": 9001,
                    "seed": 1,
                    "wall_timeout_s": 60.0,
                    "max_events": 1_000_000,
                    "simulation_budget_ps": 10_000_000_000,
                },
            }
        ),
        encoding="utf-8",
    )
    lower_cfg = SerialStepLowererConfig(
        _dims(),
        (0, 4),
        provider=_FixedProvider(32_000_000),
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    client = CosimSessionClient(
        session_id="live-subproc-0",
        expected_result_mode="compatibility-v2",
        command=(sys.executable, "-m", "simllm.backends.cosim_htsim", "--config-json", str(cfg_json)),
        env=env,
    )
    clock = VirtualClock(start_ps=0)
    sink = HtsimCosimStepSink(lower_cfg, client)
    sink.bind_clock(clock)
    with client:
        for step_idx in range(3):
            res = sink(_step_record(step_idx, clock.now_ps, batch=16))
            assert res.step_latency_ps == 49_331_200
        close_q = client.close()
    assert close_q.last_accepted_native_sequence == 48

    # 2. Compact-device v3 mode with live HTSIM FlowSession backend.
    compact_cfg = _build_compact_store_fixture(tmp_path / "compact-store")
    flow_cfg = FlowSessionConfig(
        "rnic-nn",
        8,
        400_000_000_000,
        HARDWARE_SHA,
        9001,
        seed=1,
        simulation_budget_ps=10_000_000_000,
    )
    backend_v3 = HtsimCosimBackend(
        HtsimCosimSessionConfig(
            session_id="live-compact-v3",
            flow_session=flow_cfg,
            htsim_binary=binary,
            lowerer_config=lower_cfg,
            compact_device_config=compact_cfg,
        )
    )
    server_v3 = CosimSessionServer(backend_v3)
    client_v3 = CosimSessionClient(
        session_id="live-compact-v3",
        expected_result_mode="compact-device-v3",
        server=server_v3,
    )
    clock_v3 = VirtualClock(start_ps=0)
    sink_v3 = HtsimCosimStepSink(lower_cfg, client_v3)
    sink_v3.bind_clock(clock_v3)
    with client_v3:
        for step_idx in range(2):
            res_v3 = sink_v3(_step_record(step_idx, clock_v3.now_ps, batch=16))
            assert res_v3.run_provenance_ref is not None
            assert res_v3.step_latency_ps == 49_331_200
    assert len(client_v3.ledger.entries) > 0

    # 3. Cross-step unquiesced rnic-cn background contention and SQ high-watermark check.
    cn_cfg = FlowSessionConfig(
        "rnic-cn",
        2,
        200_000_000_000,
        HARDWARE_SHA,
        9001,
        seed=1,
        simulation_budget_ps=1_000_000_000,
    )
    cn_backend = HtsimCosimBackend(
        HtsimCosimSessionConfig(
            session_id="live-cn-ret",
            flow_session=cn_cfg,
            htsim_binary=binary,
        )
    )
    cn_client = CosimSessionClient(
        session_id="live-cn-ret",
        server=CosimSessionServer(cn_backend),
    )

    def one_way(step_idx: int, rel_ps: int) -> tuple[StepRecord, ExecutionGraph]:
        ph = RequestPhase.PREFILL if step_idx == 0 else RequestPhase.DECODE
        rec = StepRecord(step_idx, rel_ps, [ScheduledRequest("ret0", ph, 1, step_idx + 1)])
        eid = f"cn-step-{step_idx}"
        corr = OperationCorrelation(request_ids=("ret0",), batch_id=eid, layer=0)
        c0 = ExecutionOperation(
            f"{eid}:c0", 0, "cuda:0:compute", ComputeWork("k", (("t", 1),), 1, 1, 1_000_000), correlation=corr
        )
        c1 = ExecutionOperation(
            f"{eid}:c1", 1, "cuda:1:compute", ComputeWork("k", (("t", 1),), 1, 1, 1_000_000), correlation=corr
        )
        xf = ExecutionOperation(
            f"{eid}:xf",
            0,
            "cuda:0:nccl",
            CollectiveWork("all-to-allv", (0, 1), 0, "pairwise", "dispatch", ((0, 1, 4096),)),
            depends_on=(c0.operation_id, c1.operation_id),
            correlation=corr,
        )
        return rec, ExecutionGraph(eid, step_idx, rel_ps, (c0, c1, xf), (xf.operation_id,))

    with cn_client:
        r0_cn, g0_cn = one_way(0, 0)
        out0_cn = cn_client.execute_step(
            r0_cn,
            g0_cn,
            await_step_quiescence=False,
            background_flows=(
                {
                    "flow_id": "bg-1m",
                    "operation_id": "bg-1m",
                    "source": 0,
                    "destination": 1,
                    "payload_bytes": 1_048_576,
                    "eligible_at_ps": 1_000_000,
                },
            ),
        )
        assert out0_cn.quiescent is False
        assert out0_cn.quiesced_at_ps is None
        r1_cn, g1_cn = one_way(1, out0_cn.step_result.completed_at_ps)
        out1_cn = cn_client.execute_step(r1_cn, g1_cn, await_step_quiescence=False)
        q_cn = cn_client.quiesce()
        close_cn = cn_client.close()
    assert q_cn.quiesced_at_ps >= out1_cn.step_result.completed_at_ps
    assert close_cn.authority_counters.get("max_sq_high_watermark", 0) >= 2
