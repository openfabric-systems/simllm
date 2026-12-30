"""Regression tests for BACK-53 (`rnic_subsystem_bus_v1`)."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = ROOT / "examples" / "rnic_subsystem_bus_v1"
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
RUNNER_PATH = STUDY_DIR / "run_study.py"

EXPECTED_FREEZE_SHA256 = (
    "8e67ae88ff9ccf4a692e821ff34c36ad7ef943d97ecef6a1024da8ab3635bd24"
)
EXPECTED_FREEZE_MD_SHA256 = (
    "946f60016cd5e0bc0e828f38dd6fd09102d5828f2a89ccff50dd0ac9fa4807c7"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _load_runner() -> Any:
    spec = importlib.util.spec_from_file_location(
        "rnic_subsystem_bus_v1_run_study", RUNNER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _canonical_probe_fixture(expectations: dict[str, Any]) -> dict[str, Any]:
    oracles = expectations["frozen_rnic_bus_oracles"]
    e6 = copy.deepcopy(oracles["e6_hostmem_flit_width_ladder"])
    for width in ("16", "32", "64"):
        e6[width]["done_ps"] = 83034
    return {
        "b1_qpc_toggle": {
            "qpc_off_crossings": 7,
            "qpc_off_vc1_crossings": 0,
            "qpc_off_vc2_flits": 4,
            "qpc_off_vc3_flits": 5,
            "qpc_on_crossings": 9,
            "qpc_on_vc1_crossings": 2,
            "qpc_on_vc2_flits": 4,
            "qpc_on_vc3_flits": 5,
        },
        "b2_progression": {
            "hostmem_1wqe_crossings": 17,
            "hostmem_1wqe_link_flits": 324,
            "pcie_dma_1wqe_crossings": 9,
            "pcie_dma_1wqe_link_flits": 22,
            "scalar_1wqe_crossings": 4,
            "scalar_1wqe_link_flits": 13,
        },
        "b4_cca_control": {
            "clean_jct_ps": 2331200,
            "congested_bus_off_jct_ps": 3392245,
            "congested_jct_ps": 3392245,
            "congested_vc0_crossings": 8,
            "rate_cuts": 2,
        },
        "b5_shared_multi_qp": {
            "crossings": 34,
            "events": 68,
            "link_flits": 648,
            "qp1_events": 34,
            "qp2_events": 34,
            "qp_alternations": 3,
        },
        "b6_quiet_mode": {
            "counters_match": True,
            "quiet_retained_events": 0,
        },
        "e1_scalar": copy.deepcopy(oracles["e1_scalar_1wqe_32b_flit"]),
        "e2_pcie_dma": copy.deepcopy(oracles["e2_pcie_dma_2wqe_batch_32b_flit"]),
        "e3_tracked_hostmem": copy.deepcopy(
            oracles["e3_tracked_hostmem_1wqe_4096b_32b_flit"]
        ),
        "e4_packetized_cca": {
            **copy.deepcopy(
                oracles["e4_packetized_cca_3pkt_and_controls_32b_flit"]
            ),
            "jct_ps": 2081600,
        },
        "e5_fanout_fanin": copy.deepcopy(
            oracles["e5_fanout3_fanin2_mesh_3x2_32b_flit"]
        ),
        "e6_flit_ladder": e6,
        "g3_neutrality": {
            "hostmem_neutral": True,
            "packetized_congested_neutral": True,
            "scalar_neutral": True,
        },
        "g5_bijection_all_ok": True,
        "refusals": [
            {"id": ref_id, "message": "rejected", "rejected": True}
            for ref_id in expectations["evidence_classes"]["refusal_controls"]
        ],
    }


def test_rnic_subsystem_bus_frozen_expectations_integrity() -> None:
    assert _lf_sha256(EXPECTATIONS_PATH) == EXPECTED_FREEZE_SHA256
    assert _lf_sha256(STUDY_DIR / "expectations.md") == EXPECTED_FREEZE_MD_SHA256
    payload = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    assert payload["study_id"] == "rnic_subsystem_bus_v1"
    assert payload["tasks"] == ["BACK-53"]
    assert payload["calibration_claim"] is False
    assert payload["subsystems"] == [
        "queue_core",
        "pcie_dma",
        "qpc_management",
        "cca",
    ]
    assert payload["virtual_channels"] == [
        "vc0_control",
        "vc1_context",
        "vc2_dma",
        "vc3_completion",
    ]
    classes = payload["evidence_classes"]
    assert len(classes["fatal_guards"]) == 6
    assert len(classes["exact_oracles"]) == 6
    assert len(classes["prospective_behavioral_instances"]) == 6
    assert len(classes["refusal_controls"]) == 10


def test_rnic_subsystem_bus_scoring_accepts_canonical_and_rejects_drift() -> None:
    runner = _load_runner()
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    probe = _canonical_probe_fixture(expectations)
    scored = runner.evaluate_probe_payload(probe, expectations)
    assert all(scored["exact_oracles"].values())
    assert all(scored["prospective_behavioral_instances"].values())
    assert all(scored["refusal_controls"].values())

    # Perturbing E3 link_flits fails E3 while keeping classes separate.
    drifted_e3 = copy.deepcopy(probe)
    drifted_e3["e3_tracked_hostmem"]["link_flits"] += 1
    scored_e3 = runner.evaluate_probe_payload(drifted_e3, expectations)
    assert (
        scored_e3["exact_oracles"][
            "E3_tracked_host_memory_qpc_icm_and_mtt_mpt_payload_crossing_and_flit_counts_exact"
        ]
        is False
    )
    assert all(scored_e3["refusal_controls"].values())

    # Introducing bus timing drift on B4 fails B4 immediately.
    drifted_b4 = copy.deepcopy(probe)
    drifted_b4["b4_cca_control"]["congested_jct_ps"] += 1
    scored_b4 = runner.evaluate_probe_payload(drifted_b4, expectations)
    assert (
        scored_b4["prospective_behavioral_instances"][
            "B4_cca_cnp_and_pfc_pause_cross_vc0_control_and_stretch_wire_jct_with_zero_bus_delay"
        ]
        is False
    )

    # Missing a refusal control fails only that refusal check.
    drifted_ref = copy.deepcopy(probe)
    drifted_ref["refusals"][0]["rejected"] = False
    scored_ref = runner.evaluate_probe_payload(drifted_ref, expectations)
    assert (
        scored_ref["refusal_controls"][
            "R01_unsupported_bus_config_version_rejected"
        ]
        is False
    )


def test_rnic_subsystem_bus_native_headers_and_sources_exist() -> None:
    header = (
        ROOT
        / "simllm"
        / "backends"
        / "rnic"
        / "include"
        / "simllm"
        / "rnic"
        / "rnic_subsystem_bus.h"
    )
    source = (
        ROOT
        / "simllm"
        / "backends"
        / "rnic"
        / "src"
        / "rnic_subsystem_bus.cpp"
    )
    native_test = (
        ROOT
        / "simllm"
        / "backends"
        / "rnic"
        / "tests"
        / "rnic_subsystem_bus_test.cpp"
    )
    probe = (
        ROOT
        / "simllm"
        / "backends"
        / "rnic"
        / "tools"
        / "subsystem_bus_probe.cpp"
    )
    for path in (header, source, native_test, probe):
        assert path.is_file()
    assert "simllm-rnic-subsystem-bus-v1" in header.read_text(encoding="utf-8")
    assert "simllm-rnic-bus-event-v1" in header.read_text(encoding="utf-8")
