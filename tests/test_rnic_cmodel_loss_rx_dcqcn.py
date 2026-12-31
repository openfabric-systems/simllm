"""Regression checks for BACK-62, BACK-64, and BACK-66 (`rnic_cmodel_loss_rx_dcqcn_v1`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
STUDY_DIR = ROOT / "examples" / "rnic_cmodel_loss_rx_dcqcn_v1"
EXPECTED_FROZEN_SHA256 = (
    "b289d91c087978b7d19dd5c0d98df31d5854e6874a4df5a359d963e6c21d86d5"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_rnic_cmodel_loss_rx_dcqcn_frozen_expectations() -> None:
    exp_path = STUDY_DIR / "expectations.json"
    assert _lf_sha256(exp_path) == EXPECTED_FROZEN_SHA256
    payload = json.loads(exp_path.read_text(encoding="utf-8"))
    assert payload["task_ids"] == ["BACK-62", "BACK-64", "BACK-66"]
    assert payload["calibration_claim"] is False
    assert payload["pre_registered"] is True
    assert len(payload["fatal_guards"]) == 6
    assert len(payload["exact_oracles"]) == 6
    assert len(payload["behavioral_instances"]) == 4
    assert len(payload["refusal_controls"]) == 8


def test_rnic_cmodel_loss_rx_dcqcn_published_results() -> None:
    res_path = STUDY_DIR / "results.json"
    if not res_path.is_file():
        return
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["void"] is False
    assert payload["calibration_claim"] is False
    assert payload["expectations_sha256"] == EXPECTED_FROZEN_SHA256
    assert payload["task_ids"] == ["BACK-62", "BACK-64", "BACK-66"]
    assert payload["summary"] == {
        "exact_oracles_passed": "6/6",
        "fatal_guards_held": "6/6",
        "prospective_behavioral_passed": "4/4",
        "refusal_controls_passed": "8/8",
    }
