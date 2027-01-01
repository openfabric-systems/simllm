"""The numbers of docs/papers/deepseek-decode-batch-unit.md follow from the records they name."""

from __future__ import annotations

import json
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import Any

from simllm.calibration.external_db import ExternalOperationDatabase
from simllm.calibration.external_pass_parts import EXPERT_LOADS
from simllm.deploy.service_coverage import deepseek_v3_h200_coverage

ROOT = Path(__file__).resolve().parents[1]
GPUS_PER_NODE = 8
NODES = 9


def _json(path: str) -> Any:
    return json.loads((ROOT / "examples" / path).read_text(encoding="utf-8"))


@cache
def _page() -> str:
    path = ROOT / "docs/papers/deepseek-decode-batch-unit.md"
    return " ".join(path.read_text(encoding="utf-8").split())


@cache
def _anchor(anchor_id: str) -> dict[str, Any]:
    (found,) = (
        one
        for one in _json("deployment_curve_v1/expectations.json")["anchors"]
        if one["id"] == anchor_id
    )
    return found


def _step_ms(requests_on_a_node: int) -> float:
    return 1000 * requests_on_a_node / _anchor("sglang_decode_standard")["value"]


def test_the_published_rate_fits_the_published_latency_only_per_gpu() -> None:
    batch = _anchor("sglang_decode_standard")["batch_per_node"]
    on_each_gpu, on_the_node = _step_ms(GPUS_PER_NODE * batch), _step_ms(batch)
    assert (
        f"With {batch} requests on each of eight GPUs, 22,282 tokens per second and node are a "
        f"token every {on_each_gpu:.1f} ms. With {batch} requests on the whole node they would "
        f"be a token every {on_the_node:.1f} ms."
    ) in _page()
    latency = _anchor("sglang_inter_token_latency")
    assert (latency["value"], latency["unit"]) == (100, "milliseconds")
    assert abs(on_each_gpu - latency["value"]) < 10
    assert f"`--max-running-requests {NODES * GPUS_PER_NODE * batch}`" in _page()


def test_the_page_says_whose_prefill_is_near_the_profile() -> None:
    prefill = _anchor("sglang_prefill_delta")
    here, profile = (
        prefill[f"compared_{name}_value"] for name in ("sglang", "deepseek_normalized")
    )
    less = 100 * (1 - here / profile)
    assert less > 3 * prefill["value"]
    assert (
        f"DeepSeek's profile has {profile:,}, and {here:,} are {less:.0f} percent less."
    ) in _page()


def test_the_page_names_the_batches_that_the_studies_used() -> None:
    page = _page()
    for name, anchor_id in (
        ("standard decode", "sglang_decode_standard"),
        ("simulated multi-token prediction", "sglang_decode_simulated_mtp"),
    ):
        batch = _anchor(anchor_id)["batch_per_node"]
        used = batch // GPUS_PER_NODE
        assert f"{name}: requests on each GPU | {used} | {batch} |" in page
    shape = _json("deployment_curve_v1/core64_shape_result.json")
    assert shape["per_rank_shape"]["requests_per_rank"] == 32

    for study in ("deployment_frontier_v1", "deployment_scan_v1", "frontier_ladder_v1"):
        assert f"`{study}`" in page
    (point,) = _json("deployment_frontier_v1/expectations.json")["published_context"]["paired"]
    used = point["tokens_per_second_per_node"] / point["batch_per_node"]
    assert f"tokens per second for each request | {used:.1f} | {used / GPUS_PER_NODE:.1f} |" in page


def test_the_page_counts_the_tokens_of_the_experts_of_a_gpu() -> None:
    experts_of_a_token, slots, slots_of_a_gpu = 8, 288, 4

    def tokens(requests: int) -> Fraction:
        return Fraction(requests * experts_of_a_token * slots_of_a_gpu, slots)

    one_node, all_nodes = tokens(256), tokens(NODES * 256)
    capture = 32 * experts_of_a_token
    assert one_node / capture == Fraction(1, 9)
    assert all_nodes == capture
    assert (
        f"the four slots of a GPU get {float(one_node):.1f} tokens, one ninth of the {capture} "
        "in the capture."
    ) in _page()
    assert f"with 32 requests on each GPU that makes {all_nodes}, as in the capture." in _page()
    assert (
        f"With 256 requests on each GPU it makes {int(tokens(NODES * GPUS_PER_NODE * 256)):,}."
    ) in _page()
    study = _json("deployment_curve_v1/core63_clean_calibration_result.json")["calibration_only"]
    before = float(study["current"]["prediction_tokens_per_second_per_node"])
    assert (
        f"the prediction was {before:,.0f} tokens per second and node without the one ninth, "
        "and it is 9,545 with it."
    ) in _page()


def test_the_page_compares_the_batches_on_measured_parts() -> None:
    result = _json("deployment_curve_v1/core64_shape_result.json")["calibration_only"]
    predicted = float(result["final_prediction_tokens_per_second_per_node"])
    below = -float(result["final_signed_residual_percent"])
    assert (
        f"The flagship predicts {predicted:,.0f} tokens per second and node for the standard "
        f"decode, {below:.0f} percent less than the published 22,282."
    ) in _page()

    database = ExternalOperationDatabase.load()
    estimates = {}
    for load in EXPERT_LOADS:
        coverage = deepseek_v3_h200_coverage(
            database, "decode", inventory_sha256="0" * 64, expert_load=load
        )
        rates = []
        for batch in (32, 256):
            step = coverage.service(64, batch, 2049)
            assert step.measured
            rates.append(GPUS_PER_NODE * batch * 10**12 / step.duration_ps)
        estimates[load] = predicted * rates[1] / rates[0]
        if load == "power_law_1.01_eplb":
            assert (
                f"64 GPUs with 32 requests of 2,049 tokens on each come to {rates[0]:,.0f} "
                f"tokens per second and node, and with 256 requests to {rates[1]:,.0f}"
            ) in _page()
    balanced = estimates.pop("power_law_1.01_eplb")
    assert (
        f"it would predict {balanced:,.0f} tokens per second and node, and with the other loads "
        f"of the experts in these tables {min(estimates.values()):,.0f} to "
        f"{max(estimates.values()):,.0f}."
    ) in _page()
    assert max(estimates.values()) < 22282 < balanced


def test_the_page_gives_the_result_of_the_study_at_the_published_batch() -> None:
    (standard, _) = _json("published_decode_batch_v1/results.json")["anchors"].values()
    assert standard["published"] == 22282 and not standard["passed"]
    assert (
        f"With 256 requests on each GPU it gives {standard['found']:,.0f} tokens per second and "
        f"node. That is {standard['error_percent']:.1f} percent more than the published run, and "
        "its limit was 10."
    ) in _page()
    picture = _json("published_decode_batch_v1/pictures.json")["tbo-overall.png"]
    two, one = (
        picture["tokens_per_second_and_node"][form]["32"] for form in ("two batches", "one batch")
    )
    assert f"{one:,} tokens per second and node, and {two:,} with the overlap" in _page()
    result = _json("deployment_curve_v1/core64_shape_result.json")["calibration_only"]
    flagship = float(result["final_prediction_tokens_per_second_per_node"])
    assert (
        f"the flagship is {100 * (flagship / one - 1):.0f} percent too fast, and not "
        f"{-float(result['final_signed_residual_percent']):.0f} percent too slow."
    ) in _page()
