"""Unit tests for BACK-12 TX/RX hardware pipelines and cross-layer fault boundary."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest


@pytest.mark.skipif(
    shutil.which("cmake") is None or shutil.which("ctest") is None,
    reason="cmake and ctest are required to build native simllm_rnic tests",
)
def test_rnic_hw_tx_rx_pipeline_oracles_and_fault_boundaries(
    tmp_path: Path,
) -> None:
    from examples.rnic_hw_tx_rx_pipeline_v1.run_study import build_and_probe

    result = build_and_probe(allow_dirty=True, output_dir=tmp_path / "back12")
    assert result["verdict"] == "PASS"
    assert result["calibration_claim"] is False
    assert result["counts"]["fatal_guards"] == {"passed": 6, "total": 6}
    assert result["counts"]["exact_oracles"] == {"passed": 8, "total": 8}
    assert result["counts"]["behavioral_instances"] == {"passed": 6, "total": 6}
    assert result["counts"]["refusal_controls"] == {"passed": 10, "total": 10}
