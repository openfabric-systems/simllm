"""Unit tests for CORE-45 live device-model provenance v2 and step-result v3."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from examples.device_model_provenance_v1.run_study import execute_study
from simllm.core import (
    RESULT_V3_SCHEMA,
    RUN_PROVENANCE_V2_SCHEMA,
    AdditiveVisitTotals,
    DeviceModelProvenanceEntry,
    LatencyAttribution,
    PrecisionConfig,
    ProvenanceAcceptanceStatus,
    ProvenanceStepResult,
    ProvenanceTargetBasis,
    RequestMetric,
    RequestPhase,
    RunProvenanceRef,
    RunProvenanceV2,
    StepResult,
    assert_compatible_provenance_v2,
    decode_provenance_step_transaction,
    encode_provenance_step_transaction,
    group_compatible_provenance_v2,
    run_provenance_from_json,
    run_provenance_v2_from_bytes,
    run_provenance_v2_sha256,
    run_provenance_v2_to_bytes,
    run_provenance_v2_to_json,
    step_result_from_json,
    step_result_to_json,
    step_result_v3_from_json,
    step_result_v3_to_json,
    write_run_provenance_v2,
)


def _sample_provenance(
    *,
    env_b: str = "2" * 64,
    status_b: ProvenanceAcceptanceStatus = ProvenanceAcceptanceStatus.CANDIDATE,
    basis_b: ProvenanceTargetBasis = ProvenanceTargetBasis.ARCHITECTURE_DERIVED,
) -> RunProvenanceV2:
    graph_sha = "a" * 64
    return RunProvenanceV2(
        source_schema="simllm-execution-graph-v1",
        source_sha256=graph_sha,
        precision=PrecisionConfig.compatibility(),
        instance_graph_sha256=graph_sha,
        resolved_device_binding_closure_sha256="b" * 64,
        device_models=(
            DeviceModelProvenanceEntry(
                device_instance_id="gpu-0",
                device_model_id="a100-silicon",
                device_model_sha256="c" * 64,
                acceptance_status=ProvenanceAcceptanceStatus.VALIDATED,
                target_basis=ProvenanceTargetBasis.TARGET_SILICON,
                operating_envelope_sha256="1" * 64,
            ),
            DeviceModelProvenanceEntry(
                device_instance_id="gpu-1",
                device_model_id="a100-sim",
                device_model_sha256="d" * 64,
                acceptance_status=status_b,
                target_basis=basis_b,
                operating_envelope_sha256=env_b,
            ),
        ),
    )


def _sample_v3_result(prov_sha: str) -> StepResult:
    metric = RequestMetric(
        request_id="req-1",
        phase=RequestPhase.DECODE,
        token_index=2,
        completed_at_ps=5_000,
        latency_ps=2_000,
        ttft_ps=3_000,
        tpot_ps=Fraction(2_000, 1),
        attribution=LatencyAttribution(kernel_ps=2_000),
        additive_visit_totals=AdditiveVisitTotals(service_ps=2_000, visit_count=1),
    )
    return ProvenanceStepResult(
        step_index=1,
        step_latency_ps=2_000,
        completed_at_ps=5_000,
        request_metrics=(metric,),
        additive_visit_totals=AdditiveVisitTotals(service_ps=2_000, visit_count=1),
        run_provenance_ref=RunProvenanceRef(sha256=prov_sha),
    )


def test_run_provenance_v2_and_step_result_v3_round_trip(tmp_path: Path) -> None:
    prov = _sample_provenance()
    raw = run_provenance_v2_to_bytes(prov)
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")
    prov_sha = run_provenance_v2_sha256(prov)
    assert prov_sha == hashlib.sha256(raw).hexdigest()
    assert run_provenance_v2_from_bytes(raw) == prov

    prov_file = write_run_provenance_v2(prov, tmp_path / "prov.json")
    result = _sample_v3_result(prov_sha)

    with pytest.raises(ValueError, match="forbids run_provenance_ref"):
        step_result_to_json(result)

    v3_payload = step_result_v3_to_json(result, provenance_path=prov_file)
    assert v3_payload["schema"] == RESULT_V3_SCHEMA
    assert v3_payload["run_provenance_ref"] == {
        "schema": RUN_PROVENANCE_V2_SCHEMA,
        "sha256": prov_sha,
    }
    assert step_result_v3_from_json(v3_payload, provenance_path=prov_file) == result

    with pytest.raises(ValueError, match="unknown fields"):
        run_provenance_from_json(run_provenance_v2_to_json(prov))
    with pytest.raises(ValueError, match="unsupported schema"):
        step_result_from_json(v3_payload)


def test_transaction_and_heterogeneous_grouping(tmp_path: Path) -> None:
    prov_a = _sample_provenance(env_b="2" * 64)
    prov_a_step2 = replace(
        prov_a,
        source_sha256="e" * 64,
        instance_graph_sha256="e" * 64,
    )
    prov_b = _sample_provenance(env_b="3" * 64)

    assert_compatible_provenance_v2((prov_a, prov_a_step2))
    with pytest.raises(ValueError, match="disagrees with anchor"):
        assert_compatible_provenance_v2((prov_a, prov_b))
    groups = group_compatible_provenance_v2((prov_a, prov_b, prov_a_step2))
    assert groups == ((prov_a, prov_a_step2), (prov_b,))

    result = _sample_v3_result(run_provenance_v2_sha256(prov_a))
    frames = encode_provenance_step_transaction(result, prov_a)
    assert decode_provenance_step_transaction(frames) == (prov_a, result)

    with pytest.raises(ValueError, match="exact two frames"):
        decode_provenance_step_transaction((frames[1],))
    with pytest.raises(ValueError):
        decode_provenance_step_transaction((frames[1], frames[0]))


def test_execute_study_passes_all_live_and_refusal_checks(tmp_path: Path) -> None:
    summary = execute_study(
        tmp_path / "study-run",
        {
            "as_of_commit": "0" * 40,
            "expectations_commit": "0" * 40,
            "expectations_sha256": "0" * 64,
            "run_head": "0" * 40,
        },
    )
    assert summary["status"] == "PASS"
    assert summary["fatal_guards"]["held"] == 8
    assert summary["exact_oracle_live_publication"]["held"] == 5
    assert summary["exact_oracle_compatibility_locks"]["held"] == 4
    assert summary["prospective_refusal_matrix"]["held"] == 12
    # Ensure compact output is JSON-serializable without local paths.
    encoded = json.dumps(summary)
    assert str(tmp_path) not in encoded
