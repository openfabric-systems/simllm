"""Unit tests for the SGL-36 disaggregated SGLang load-delay mechanism freeze."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from examples.sglang_pd_load_surface_v1.run_study import (
    EXPECTATIONS_PATH,
    EXPECTATIONS_SHA256,
    SURFACE_PATH,
    SURFACE_SHA256,
    _sha256,
    analyze_observation,
    verify_preservation_manifests,
)
from examples.sglang_pd_load_surface_v1.sglang_service_model import (
    HANDOFF_PS,
    HELD_OUT_LOADS,
    OFFERED_LOADS,
    OUTPUT_TOKENS,
    PS_PER_SECOND,
    REQUESTS_PER_CELL,
    build_surface_predictions,
    decode_step_service_ps,
    fraction_from_json,
    fraction_json,
    load_surface_points,
    prefill_step_service_ps,
    simulate_cell,
)
from simllm.adapters.sglang.pd_session import SglangPdCurvePoint
from simllm.core.pd_session import (
    PACKET_KV_HANDOFF_AUTHORITY,
    DeclaredKvHandoffPolicy,
    DisaggregatedRequestTimeline,
    KvHandoffEvent,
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


def _timeline_json(
    request_id: str,
    *,
    admitted_at_ps: int,
    prefill_service_ps_val: int,
    handoff_ps_val: int,
    decode_step_ps_val: int,
    packet: bool = False,
) -> tuple[dict[str, object], dict[str, int]]:
    prefill_done = admitted_at_ps + prefill_service_ps_val
    if packet:
        handoff = KvHandoffEvent(
            request_id=request_id,
            kv_bytes=393_216,
            submitted_at_ps=prefill_done,
            eligible_at_ps=prefill_done + 20_000_000,
            started_at_ps=prefill_done + 20_000_000,
            finished_at_ps=prefill_done + handoff_ps_val,
            completed_at_ps=prefill_done + handoff_ps_val,
            pricing_arm="packet",
            authority=PACKET_KV_HANDOFF_AUTHORITY,
        )
    else:
        handoff = DeclaredKvHandoffPolicy(handoff_ps_val).schedule(
            request_id=request_id,
            submitted_at_ps=prefill_done,
            kv_bytes=393_216,
        )
    decode_done = tuple(
        handoff.completed_at_ps + (idx + 1) * decode_step_ps_val
        for idx in range(OUTPUT_TOKENS)
    )
    tl = DisaggregatedRequestTimeline(
        request_id=request_id,
        admitted_at_ps=admitted_at_ps,
        prefill_eligible_at_ps=admitted_at_ps,
        prefill_completed_at_ps=prefill_done,
        handoff=handoff,
        decode_eligible_at_ps=handoff.completed_at_ps,
        decode_token_completed_at_ps=decode_done,
    )
    assert tl.tpot_ps is not None
    return tl.to_json(), fraction_json(tl.tpot_ps)


def test_analyze_observation_handles_real_timeline_wire_schema() -> None:
    frozen = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    surface_payload = json.loads(SURFACE_PATH.read_text(encoding="utf-8"))
    points = load_surface_points(surface_payload)

    cells: list[dict[str, object]] = []
    ordinal = 1
    for curve in frozen["curves"]:
        pe = int(curve["prefill_engines"])
        de = int(curve["decode_engines"])
        pt = int(curve["prompt_tokens"])
        for pt_row in curve["points"]:
            ld = int(pt_row["offered_load_requests_per_second"])
            sim = simulate_cell(
                points,
                prefill_engines=pe,
                decode_engines=de,
                prompt_tokens=pt,
                offered_load=ld,
                scenario="central",
            )
            interarrival_ps = PS_PER_SECOND // ld
            p_step_ps = prefill_step_service_ps(pe, 1, pt)
            d_step_ps = decode_step_service_ps(points, de, 1, "central")
            req_rows: list[dict[str, object]] = []
            admitted_ids: list[str] = []
            for idx in range(REQUESTS_PER_CELL):
                rid = f"p{pe}-d{de}-prompt{pt}-load{ld}-request{idx}"
                admitted_ids.append(rid)
                admitted = idx * interarrival_ps
                tl_json, tpot_json = _timeline_json(
                    rid,
                    admitted_at_ps=admitted,
                    prefill_service_ps_val=p_step_ps,
                    handoff_ps_val=HANDOFF_PS,
                    decode_step_ps_val=d_step_ps,
                )
                req_rows.append(
                    {
                        "request_id": rid,
                        "timeline": tl_json,
                        "prefill_engine_id": "p0",
                        "decode_engine_id": "d0",
                        "prefill_internal_request_id": f"prefill-{ordinal}-{idx}",
                        "decode_internal_request_id": f"decode-{ordinal}-{idx}",
                        "bootstrap_token_id": 512,
                        "decode_token_ids": [512] * OUTPUT_TOKENS,
                        "join_metadata": {},
                        "prefill_step_latencies_ps": [p_step_ps],
                        "decode_step_latencies_ps": [d_step_ps] * OUTPUT_TOKENS,
                        "tpot_ps": tpot_json,
                    }
                )
            total_out = REQUESTS_PER_CELL * OUTPUT_TOKENS
            tput = sim["throughput_tps"]
            first_admitted = 0
            last_completed = int(Fraction(total_out * PS_PER_SECOND, 1) / tput)
            cp = SglangPdCurvePoint(
                offered_load_requests_per_second=Fraction(ld),
                aggregated_output_throughput_tokens_per_second=tput,
                per_token_request_delay_ps=sim["per_token_delay_ps"],
                request_count=REQUESTS_PER_CELL,
                output_token_count=total_out,
                first_admitted_at_ps=first_admitted,
                last_completed_at_ps=last_completed,
            )
            cells.append(
                {
                    "cell_ordinal": ordinal,
                    "prefill_engines": pe,
                    "decode_engines": de,
                    "prompt_tokens": pt,
                    "offered_load_requests_per_second": ld,
                    "held_out": ld in HELD_OUT_LOADS,
                    "interarrival_ps": interarrival_ps,
                    "pool_metadata": {
                        "engine_count": pe + de,
                        "process_ids": [900_000 + ordinal * 10 + i for i in range(pe + de)],
                    },
                    "admitted_request_ids": admitted_ids,
                    "handoff_request_ids": list(admitted_ids),
                    "requests": req_rows,
                    "maximum_prefill_batch_size": int(sim["max_prefill_batch_size"]),
                    "maximum_decode_batch_size": int(sim["max_decode_batch_size"]),
                    "curve_point": cp.to_json(),
                    "quantiles": {
                        "ttft_p50_ps": fraction_json(sim["ttft_p50_ps"]),
                        "ttft_p95_ps": fraction_json(sim["ttft_p95_ps"]),
                        "tpot_p50_ps": fraction_json(sim["tpot_p50_ps"]),
                        "tpot_p95_ps": fraction_json(sim["tpot_p95_ps"]),
                    },
                    "engine_audit": {
                        "cached_tokens_total": 0,
                        "retraction_detected": False,
                        "step_latencies_ps": [
                            prefill_step_service_ps(pe, 1, pt),
                            decode_step_service_ps(points, de, 1, "central"),
                        ],
                        "decode_pricing_provenances": [
                            {
                                "calibration_claim": False,
                                "acceptance_status": "candidate",
                                "lookup_hits": REQUESTS_PER_CELL * OUTPUT_TOKENS,
                                "lookup_misses": 0,
                                "exact_hits": REQUESTS_PER_CELL * OUTPUT_TOKENS,
                                "interpolated_hits": 0,
                                "selected_batch_sizes": [1],
                            }
                            for _ in range(de)
                        ],
                    },
                    "forbidden_candidate_access_count": 0,
                }
            )
            ordinal += 1

    def _triplet(decode_ps: int) -> dict[str, object]:
        p_ps = prefill_step_service_ps(1, 1, 8)
        t100, tpot100 = _timeline_json(
            "c100",
            admitted_at_ps=0,
            prefill_service_ps_val=p_ps,
            handoff_ps_val=HANDOFF_PS,
            decode_step_ps_val=decode_ps,
        )
        t200, tpot200 = _timeline_json(
            "c200",
            admitted_at_ps=10_000_000_000,
            prefill_service_ps_val=p_ps,
            handoff_ps_val=200_000_000,
            decode_step_ps_val=decode_ps,
        )
        tpkt, tpotpkt = _timeline_json(
            "pkt",
            admitted_at_ps=20_000_000_000,
            prefill_service_ps_val=p_ps,
            handoff_ps_val=23_081_600,
            decode_step_ps_val=decode_ps,
            packet=True,
        )
        return {
            "constant_100ms": {"timeline": t100, "tpot_ps": tpot100},
            "constant_200ms": {"timeline": t200, "tpot_ps": tpot200},
            "packet_400g": {"timeline": tpkt, "tpot_ps": tpotpkt},
            "packet_artifact_summary": {
                "aggregate_kv_bytes": 393_216,
                "chunks": 8,
                "flows": 8,
                "packet_service_ps": 3_081_600,
                "prefill_ranks": list(range(8)),
                "decode_ranks": list(range(8, 16)),
            },
            "packet_artifact_count_before": 0,
            "packet_artifact_count_after_constants": 0,
            "step_latencies_ps": [p_ps, decode_ps],
        }

    obs = {
        "schema": "simllm-sglang-pd-load-surface-raw-result-v1",
        "provenance": {"run_head": "deadbeef" * 5},
        "cells": cells,
        "isolated_controls": {
            "uncalibrated": _triplet(76_800_000),
            "surface_priced": _triplet(1_112_112_000),
            "forbidden_candidate_access_count": 0,
        },
    }
    scored = analyze_observation(obs, frozen)
    assert scored["status"] == "PASS"
    assert scored["fatal_guards"]["findings"] == []
    assert scored["prospective_held_out_bands"]["held"] == 60
    assert scored["prospective_segment_directions"]["throughput"]["held"] == 36
    assert (
        scored["prospective_segment_directions"]["per_token_request_delay"]["held"]
        == 36
    )
    assert scored["prospective_batching_regime"]["held"] == 6
