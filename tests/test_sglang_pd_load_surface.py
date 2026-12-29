"""Unit tests for the SGL-36 disaggregated SGLang load-delay mechanism freeze."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from examples.sglang_pd_load_surface_v1.run_study import (
    EXPECTATIONS_PATH,
    EXPECTATIONS_SHA256,
    SURFACE_PATH,
    SURFACE_SHA256,
    _sha256,
    verify_preservation_manifests,
)
from examples.sglang_pd_load_surface_v1.sglang_service_model import (
    HELD_OUT_LOADS,
    OFFERED_LOADS,
    build_surface_predictions,
    decode_step_service_ps,
    fraction_from_json,
    load_surface_points,
    prefill_step_service_ps,
)


def test_frozen_expectations_match_first_principles_service_model() -> None:
    assert _sha256(EXPECTATIONS_PATH) == EXPECTATIONS_SHA256
    assert _sha256(SURFACE_PATH) == SURFACE_SHA256

    frozen = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    surface_payload = json.loads(SURFACE_PATH.read_text(encoding="utf-8"))
    points = load_surface_points(surface_payload)
    recomputed = build_surface_predictions(points)
    assert frozen["curves"] == recomputed

    assert len(recomputed) == 6
    held_out_points = 0
    for curve in recomputed:
        assert len(curve["points"]) == len(OFFERED_LOADS) == 7
        assert [s["throughput_direction"] for s in curve["segments"]] == [
            "increase"
        ] * 6
        assert [s["per_token_delay_direction"] for s in curve["segments"]] == [
            "flat",
            "increase",
            "increase",
            "increase",
            "increase",
            "increase",
        ]
        for pt in curve["points"]:
            if pt["offered_load_requests_per_second"] in HELD_OUT_LOADS:
                assert pt["held_out"] is True
                held_out_points += 1
                for metric, band in pt["bands"].items():
                    pred = fraction_from_json(pt["predicted"][metric])
                    lo = fraction_from_json(band["lower"])
                    hi = fraction_from_json(band["upper"])
                    assert lo <= pred <= hi
    assert held_out_points == 12


def test_closed_form_single_step_anchors_and_preservation_manifests() -> None:
    surface_payload = json.loads(SURFACE_PATH.read_text(encoding="utf-8"))
    points = load_surface_points(surface_payload)
    assert prefill_step_service_ps(1, 1, 8) == 87_504_000
    assert prefill_step_service_ps(2, 3, 16) == 548_799_360
    assert decode_step_service_ps(points, 1, 1, "central") == 1_112_112_000

    frozen = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    audit = verify_preservation_manifests(frozen["preservation_manifests"])
    assert len(audit) == 6


def test_load_surface_points_rejects_contaminated_or_claimed_records(
    tmp_path: Path,
) -> None:
    base = json.loads(SURFACE_PATH.read_text(encoding="utf-8"))

    claimed = {**base, "calibration_claim": True}
    with pytest.raises(ValueError, match="calibration claim"):
        load_surface_points(claimed)

    whole_loaded = {**base, "whole_record_loaded": True}
    with pytest.raises(ValueError, match="whole candidate record"):
        load_surface_points(whole_loaded)

    leaked_b32 = {**base, "held_out_batch_32_decoded_or_captured": True}
    with pytest.raises(ValueError, match="batch-32"):
        load_surface_points(leaked_b32)
