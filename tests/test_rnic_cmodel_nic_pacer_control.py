"""Regression checks for BACK-55 and BACK-56 (`rnic_cmodel_nic_pacer_control_v1`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
STUDY_DIR = ROOT / "examples" / "rnic_cmodel_nic_pacer_control_v1"
EXPECTED_FROZEN_SHA256 = (
    "06d0c5cdf0baaebf620a6cb30c9b1804631c7bca1e8e8e5d7e7f36dde7187331"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_rnic_cmodel_nic_pacer_control_frozen_expectations() -> None:
    exp_path = STUDY_DIR / "expectations.json"
    assert _lf_sha256(exp_path) == EXPECTED_FROZEN_SHA256
    payload = json.loads(exp_path.read_text(encoding="utf-8"))
    assert payload["task_ids"] == ["BACK-55", "BACK-56"]
    assert payload["calibration_claim"] is False
    assert payload["pre_registered"] is True


def test_rnic_cmodel_nic_pacer_control_published_results() -> None:
    res_path = STUDY_DIR / "results.json"
    if not res_path.is_file():
        return
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["void"] is False
    assert payload["calibration_claim"] is False
    assert payload["expectations_sha256"] == EXPECTED_FROZEN_SHA256
    assert payload["summary"] == {
        "exact_oracles_passed": "5/5",
        "fatal_guards_held": "6/6",
        "prospective_behavioral_passed": "6/6",
        "refusal_controls_passed": "6/6",
    }
