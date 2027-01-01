"""The parts of a pass that the public H200 tables measured apart."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest

from simllm.calibration.external_db import ExternalOperationDatabase, ExternalQwen32BPassModel
from simllm.calibration.external_pass_parts import (
    PART_AXES,
    deepseek_v3_h200_parts,
    qwen3_32b_h200_prefill_parts,
)
from simllm.deploy import (
    ServiceNotCovered,
    deepseek_v3_h200_coverage,
    qwen3_32b_h200_prefill_coverage,
)

STUDY = Path(__file__).resolve().parents[1] / "examples/deploy_service_coverage_v1"
SHA = "d" * 64
# The logarithms and powers of another platform may end on another picosecond.
NEAR_PS = 2


@cache
def _database() -> ExternalOperationDatabase:
    return ExternalOperationDatabase.load()


@cache
def _frozen() -> dict:
    return json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))["predictions"]


@cache
def _coverage(name: str):
    if name == "qwen-prefill":
        return qwen3_32b_h200_prefill_coverage(_database(), inventory_sha256=SHA)
    load = {"expert_load": "power_law_1.2"} if name.endswith("skewed") else {}
    phase = "prefill" if name == "deepseek-prefill" else "decode"
    return deepseek_v3_h200_coverage(_database(), phase, inventory_sha256=SHA, **load)


def _rows(parts) -> dict:
    return {part.name: {row.place: row for row in part.rows} for part in parts}


def test_decode_parts_of_deepseek_are_rows_and_products() -> None:
    database = _database()
    parts = deepseek_v3_h200_parts(
        database, "decode", widths=(8, 32), batches=(2, 8), lengths=(1025, 4097)
    )
    assert [(part.name, part.axes) for part in parts] == [
        ("attention", ("batch", "length")),
        ("experts", ("width", "group_tokens")),
        ("tokens", ("tokens",)),
        ("last token", ("batch",)),
    ]
    assert all(set(part.axes) <= set(PART_AXES) and part.held_out == () for part in parts)
    rows = _rows(parts)
    assert set(rows["attention"]) == {(2, 1025), (2, 4097), (8, 1025), (8, 4097)}
    # 2 and 8 requests on each of 8 and 32 GPUs, for both widths, so that they can be corners
    assert set(rows["experts"]) == {
        (width, tokens) for width in (8, 32) for tokens in (16, 64, 256)
    }
    attention = database.served_latency(
        "generation_mla_module", ("bfloat16", "fp8_block", 128, 8, 4097)
    )
    assert rows["attention"][8, 4097].duration_ps == round(61 * attention * 1e9)
    experts = database.served_latency(
        "wideep_moe",
        (
            "wideep_compute_cutlass", "fp8_block", "power_law_1.01_eplb", 8, 256, 7168, 2048,
            256, 1, 32, 64,
        ),
    )
    assert rows["experts"][32, 64].duration_ps == round(58 * experts * 1e9)
    last = database.query_gemm(m=8, n=129280, k=7168, quant_mode="bfloat16").latency_ms
    assert rows["last token"][8,].duration_ps == round(last * 1e9)
    # 58 layers with experts and three without, the norms of all 61 and the embedding
    assert rows["tokens"][8,].duration_ps > round(
        58 * database.query_gemm(m=8, n=4096, k=7168, quant_mode="fp8_block").latency_ms * 1e9
    )


def test_prefill_parts_follow_the_tokens_of_whole_prompts() -> None:
    parts = deepseek_v3_h200_parts(
        _database(), "prefill", widths=(2, 8), batches=(1, 4), lengths=(128, 512),
        last_batches=(1, 2, 8),
    )
    rows = _rows(parts)
    assert set(rows["tokens"]) == {(128,), (512,), (2048,)}
    assert set(rows["experts"]) == {
        (width, tokens) for width in (2, 8) for tokens in (256, 1024, 4096, 16384)
    }
    assert set(rows["last token"]) == {(1,), (2,), (8,)}
    assert rows["attention"][4, 512].duration_ps == round(
        61
        * _database().served_latency(
            "context_mla_module", ("bfloat16", "bfloat16", "fp8_block", 128, 512, 4)
        )
        * 1e9
    )


def test_a_place_without_a_row_is_left_out() -> None:
    parts = deepseek_v3_h200_parts(
        _database(), "decode", widths=(3, 8), batches=(2, 3), lengths=(1000, 1025)
    )
    rows = _rows(parts)
    assert set(rows["attention"]) == {(2, 1025)}
    assert set(rows["experts"]) == {(8, 16)}
    # a matrix product is never missing, because the database has a rule between its rows
    assert set(rows["tokens"]) == {(2,), (3,)}


def test_the_load_of_the_experts_changes_the_experts_only() -> None:
    even, skewed = (
        _rows(_coverage(name).parts) for name in ("deepseek-decode", "deepseek-decode-skewed")
    )
    assert even["attention"] == skewed["attention"]
    assert even["tokens"] == skewed["tokens"]
    assert set(even["experts"]) == set(skewed["experts"])
    assert (
        even["experts"][128, 16384].duration_ps < skewed["experts"][128, 16384].duration_ps
    )


@pytest.mark.parametrize(
    "cell", [(2, 1, 128), (2, 1, 8192), (2, 16, 128), (8, 1, 2048), (8, 4, 512), (8, 4, 8192)]
)
def test_the_parts_of_qwen_add_up_to_the_landed_pass(cell) -> None:
    width, batch, length = cell
    model = ExternalQwen32BPassModel(
        _database(), tensor_parallel=width, kv_cache_quant_mode="fp8", fmha_quant_mode="fp8"
    )
    landed = model.run_context(batch_size=batch, isl=length).total.latency_ms
    assert _coverage("qwen-prefill").measured_ps(*cell) == pytest.approx(landed * 1e9, abs=3)


@pytest.mark.parametrize(
    "name", ["deepseek-decode", "deepseek-decode-skewed", "deepseek-prefill", "qwen-prefill"]
)
def test_the_known_rows_say_what_was_frozen(name) -> None:
    coverage, rows = _coverage(name), _frozen()[name]
    for row in rows["known"]:
        assert coverage.measured_ps(*row[:3]) == pytest.approx(row[3], abs=NEAR_PS)
        assert coverage.service(*row[:3]).measured
    for row in (*rows["known"], *rows["read too"], *rows["blind"]):
        found = coverage.interpolated_ps(*row[:3], known_only=True)
        assert found == pytest.approx(row[3], abs=NEAR_PS)
    for cell in rows["not predicted"]:
        assert coverage.interpolated_ps(*cell, known_only=True) is None


def test_the_steps_of_the_coverages() -> None:
    decode, prefill = _coverage("deepseek-decode"), _coverage("deepseek-prefill")
    assert decode.steps("width") == prefill.steps("width") == (2, 4, 8, 16, 32, 64, 128, 256)
    assert decode.steps("batch") == tuple(2**n for n in range(10))
    assert decode.steps("length") == tuple(2**n + 1 for n in range(8, 17))
    shared = _coverage("qwen-prefill")
    assert shared.steps("width") == (2, 4, 8)
    assert prefill.steps("batch") == shared.steps("batch") == (1, 2, 4, 8, 16)
    assert prefill.steps("length") == shared.steps("length") == tuple(2**n for n in range(7, 14))
    assert all(
        coverage.evidence.value == "MEASURED-EXTERNAL" and coverage.device == "h200"
        for coverage in (decode, prefill, shared)
    )


@pytest.mark.parametrize(
    ("load", "met"),
    [
        ("power_law_1.01_eplb", 497),
        ("power_law_1.01", 462),
        ("power_law_1.2_eplb", 480),
        ("power_law_1.2", 432),
    ],
)
def test_a_load_is_interpolated_if_its_known_rows_meet_the_held_out_ones(load, met) -> None:
    coverage = deepseek_v3_h200_coverage(
        _database(), "decode", inventory_sha256=SHA, expert_load=load
    )
    assert coverage.held_out_passes == (met, 499)
    assert coverage.service(8, 32, 4097).measured
    # the corners around this pass are met with every load
    assert not replace(coverage, least_share_percent=0).service(8, 24, 3000).measured
    if met * 100 >= 95 * 499:
        assert not coverage.service(8, 24, 3000).measured
    else:
        with pytest.raises(ServiceNotCovered, match=f"{met} of 499 held-out passes"):
            coverage.service(8, 24, 3000)


@pytest.mark.parametrize(("name", "passes"), [("deepseek-prefill", 70), ("qwen-prefill", 88)])
def test_the_prefill_tables_meet_all_their_held_out_passes(name, passes) -> None:
    assert _coverage(name).held_out_passes == (passes, passes)


def test_256_gpus_are_answered_only_where_they_were_measured() -> None:
    coverage = _coverage("deepseek-decode")
    assert coverage.service(256, 2, 257).measured
    with pytest.raises(ServiceNotCovered, match="width 256, .* or the known rows do not reach"):
        coverage.service(200, 2, 257)


def test_a_pass_with_more_tokens_than_the_matrix_tables_have_is_not_covered() -> None:
    coverage = _coverage("qwen-prefill")
    (tokens,) = (part for part in coverage.parts if part.name == "tokens")
    assert max(row.place[1] for row in tokens.rows) == 32768
    assert coverage.measured_ps(2, 4, 8192) is not None
    assert coverage.measured_ps(2, 8, 8192) is None
    with pytest.raises(ServiceNotCovered, match="batch 8, length 8192 was not measured"):
        coverage.service(2, 8, 8192)


def test_every_row_has_a_key_of_its_own() -> None:
    keys: dict[str, tuple] = {}
    for name in ("deepseek-decode", "deepseek-decode-skewed", "deepseek-prefill", "qwen-prefill"):
        for part in _coverage(name).parts:
            for row in part.rows:
                what = (name.split("-")[0], part.name, row.place, row.duration_ps)
                # the two decode coverages share all rows but those of the experts
                assert keys.setdefault(row.entry_key_sha256, what) == what
    decode, skewed = _coverage("deepseek-decode"), _coverage("deepseek-decode-skewed")
    assert decode.sha256 != skewed.sha256
    assert len({coverage.sha256 for coverage in map(_coverage, _frozen())}) == 4


def test_a_key_depends_on_the_database(monkeypatch) -> None:
    def rows():
        return _rows(
            deepseek_v3_h200_parts(
                _database(), "decode", widths=(8,), batches=(2,), lengths=(1025,)
            )
        )

    before = rows()
    monkeypatch.setattr(ExternalOperationDatabase, "payload_sha256", "e" * 64)
    after = rows()
    for part, places in before.items():
        for place, row in places.items():
            assert after[part][place].duration_ps == row.duration_ps
            assert after[part][place].entry_key_sha256 != row.entry_key_sha256


def test_wrong_arguments_are_refused() -> None:
    steps = {"widths": (8,), "batches": (2,), "lengths": (1025,)}
    with pytest.raises(ValueError, match="expected 'decode' or 'prefill'"):
        deepseek_v3_h200_parts(_database(), "both", **steps)
    with pytest.raises(ValueError, match="expert_load: expected one of"):
        deepseek_v3_h200_parts(_database(), "decode", **steps, expert_load="even")
    for name, wrong in (("widths", ()), ("batches", (0,)), ("lengths", (1.5,))):
        with pytest.raises(ValueError, match=f"{name}: expected positive integers"):
            deepseek_v3_h200_parts(_database(), "decode", **{**steps, name: wrong})
        with pytest.raises(ValueError, match=f"{name}: expected positive integers"):
            qwen3_32b_h200_prefill_parts(_database(), **{**steps, name: wrong})
    with pytest.raises(ValueError, match="last_batches: expected positive integers"):
        qwen3_32b_h200_prefill_parts(_database(), **steps, last_batches=(True,))


def test_a_part_is_a_sum_without_rounding_in_between() -> None:
    database = _database()
    (_, _, tokens, _) = deepseek_v3_h200_parts(
        database, "decode", widths=(8,), batches=(32,), lengths=(1025,)
    )

    def product(n: int, k: int, kind: str = "fp8_block") -> float:
        return database.query_gemm(m=32, n=n, k=k, quant_mode=kind).latency_ms

    memory = database.query_memory_operation
    found = [
        memory(32 * 7168 * 2),
        122 * memory(32 * 4 * 7168 * 2),
        3 * product(36864, 7168),
        3 * memory(32 * 3 * 18432 * 2),
        3 * product(7168, 18432),
        58 * product(256, 7168, "bfloat16"),
        58 * product(4096, 7168),
        58 * memory(32 * 3 * 2048 * 2),
        58 * product(7168, 2048),
    ]
    assert tokens.rows[0].duration_ps == round(math.fsum(found) * 1e9)
