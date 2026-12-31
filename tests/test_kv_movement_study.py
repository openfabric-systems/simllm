"""The study of moving a KV cache still finds the times that were worked out before it ran."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
STUDY = "examples/kv_movement_v1"


def load(path: str):
    spec = importlib.util.spec_from_file_location(
        path.removesuffix(".py").replace("/", "_"), REPOSITORY / path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


arm = load(f"{STUDY}/movement_arm.py")
PREDICTED = arm.EXPECTED["predicted"]


def test_the_frozen_numbers_follow_from_their_inputs():
    predict = load(f"{STUDY}/predict.py")
    assert json.loads(json.dumps(predict.predict(arm.INPUTS))) == PREDICTED


@pytest.mark.parametrize("name", PREDICTED["movements"])
def test_a_movement_takes_the_time_of_its_link(name):
    bench, rows = arm.movement(name)
    assert rows == PREDICTED["movements"][name]["started_finished_completed_ps"]
    assert bench.wrong == [] and bench.bytes()["as_in_the_ledger"]


@pytest.mark.parametrize("name", PREDICTED["sharing"])
def test_operations_wait_only_for_what_they_share(name):
    bench, rows = arm.sharing(name)
    assert {key: row[:2] for key, row in rows.items()} == PREDICTED["sharing"][name]
    assert bench.wrong == [] and bench.bytes()["as_in_the_ledger"]


@pytest.mark.parametrize("name", PREDICTED["handoff"])
def test_a_handoff_is_part_of_the_time_per_output_token(name):
    _, found = arm.handoff(name)
    predicted = PREDICTED["handoff"][name]
    assert found["ttft_ps"] == predicted["ttft_ps"]
    assert found["tpot_ps"] == str(predicted["tpot_ps"])
    key = "attribution_of_the_second_step_ps"
    assert found[key] == predicted[key]


@pytest.mark.parametrize("name", ["a100-1024", "h100-8192"])
def test_a_link_decides_whether_to_swap_in_or_to_compute_again(name):
    predicted, today = PREDICTED["restore"][name], arm.INPUTS["restore"][name]["today"]
    found = arm.restore(name, [])
    first = {key: answer["ttft_ps"] for key, answer in found.items()}
    assert first["swapped"] == predicted["swapped_in_ttft_ps"]
    assert (first["kept"], first["again"]) == (
        today["kept_ttft_ps"], today["computed_again_ttft_ps"]
    )
    assert first["faster_link"] < first["again"] < first["slower_link"]


def test_two_pools_hold_what_they_should_after_every_step():
    _, rows = arm.offload()
    assert rows == PREDICTED["offload"]


def test_the_landed_study_of_cache_strategies_writes_its_published_file(tmp_path):
    landed = arm.EXPECTED["landed_study"]
    results = json.dumps(load(landed["program"])._run(tmp_path), indent=2) + "\n"
    assert hashlib.sha256(results.encode()).hexdigest() == landed["results_lf_sha256"]
