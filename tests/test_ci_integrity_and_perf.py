"""Regression tests for scripts/ci_integrity_and_perf.py theoretical and slowdown gates."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci_integrity_and_perf.py"


def _load_ci_harness():
    spec = importlib.util.spec_from_file_location("ci_integrity_and_perf", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def native_ci_artifacts(tmp_path_factory):
    if shutil.which("cmake") is None:
        pytest.skip("CI integrity harness test requires CMake and a C++17 compiler")
    build_root = tmp_path_factory.mktemp("ci-native-artifacts")
    rnic_dir = build_root / "rnic-release"
    nvs_dir = build_root / "nvswitch-release"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(REPO_ROOT / "simllm" / "backends" / "rnic"),
            "-B",
            str(rnic_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSIMLLM_RNIC_BUILD_TESTS=OFF",
            "-DSIMLLM_RNIC_BUILD_TOOLS=ON",
            "-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["cmake", "--build", str(rnic_dir), "--config", "Release", "--parallel", "4"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            "cmake",
            "-S",
            str(REPO_ROOT / "simllm" / "backends" / "nvswitch"),
            "-B",
            str(nvs_dir),
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["cmake", "--build", str(nvs_dir), "--config", "Release", "--parallel", "2"],
        check=True,
        capture_output=True,
        text=True,
    )
    lib_name = (
        "simllm_nvswitch.dll"
        if sys.platform == "win32"
        else (
            "libsimllm_nvswitch.dylib"
            if sys.platform == "darwin"
            else "libsimllm_nvswitch.so"
        )
    )
    nvs_lib = next(nvs_dir.rglob(lib_name))
    return rnic_dir, nvs_lib


def test_ci_integrity_and_perf_all_gates_pass(native_ci_artifacts, tmp_path: Path) -> None:
    rnic_dir, nvs_lib = native_ci_artifacts
    report_path = tmp_path / "report.json"
    summary_path = tmp_path / "summary.md"
    # Under multi-worker pytest-xdist CPU contention, run theoretical integrity gates
    # while uncontended runs (and the dedicated CI performance job) run --mode all.
    under_xdist = bool(os.environ.get("PYTEST_XDIST_WORKER"))
    mode = "integrity" if under_xdist else "all"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--mode",
            mode,
            "--rnic-build-dir",
            str(rnic_dir),
            "--nvswitch-lib",
            str(nvs_lib),
            "--report",
            str(report_path),
            "--summary-md",
            str(summary_path),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["schema"] == "simllm-ci-integrity-and-perf-v1"
    assert payload["passed"] is True
    assert payload["theoretical_check_count"] == 14
    if under_xdist:
        assert payload["performance_check_count"] == 0
    else:
        expected_perf_count = 6 if sys.platform != "win32" else 5
        assert payload["performance_check_count"] >= expected_perf_count
    assert all(row["passed"] for row in payload["theoretical_checks"])
    assert all(row["passed"] for row in payload["performance_checks"])
    md = summary_path.read_text(encoding="utf-8")
    assert "SimLLM CI Integrity & Performance Report: **PASS**" in md


def test_ci_summary_flags_failed_theoretical_or_slowdown_gate() -> None:
    harness = _load_ci_harness()
    bad_theo = [
        harness.TheoreticalCheck(
            scope="critical-region-py",
            name="synthetic_drift",
            passed=False,
            detail="residual_ps=42",
        )
    ]
    bad_perf = [
        harness.PerformanceCheck(
            scope="perf-e2e",
            name="synthetic_quadratic_regression",
            passed=False,
            metric_kind="max_4x_ratio",
            observed=15.8,
            threshold=6.5,
            small_ms=10.0,
            large_ms=158.0,
            detail="O(N^2) regression detected",
        )
    ]
    md = harness.render_markdown_summary(bad_theo, bad_perf, overall_passed=False)
    assert "**FAIL**" in md
    assert "synthetic_drift" in md
    assert "synthetic_quadratic_regression" in md
