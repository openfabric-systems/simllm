"""The tracked results of the KV study of a live vLLM engine against its frozen values.

The study needs vLLM. This test needs none: it reads the tracked files, so a result that no
longer answers a frozen check fails in every CI job. It also plays a few cells again with the
predictor, and tries again what the statistics refuse.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import pytest

STUDY = Path(__file__).parents[1] / "examples" / "vllm_kv_lifecycle_cases_v1"


def _read(name: str) -> str:
    return (STUDY / name).read_text(encoding="utf-8")


def _program(name: str) -> ModuleType:
    """Import a program of the study under a name that no other study has."""

    spec = importlib.util.spec_from_file_location(f"{STUDY.name}_{name}", STUDY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # a dataclass looks for its module by name
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


EXPECTATIONS = json.loads(_read("expectations.json"))
RESULTS = json.loads(_read("results.json"))
CELLS = EXPECTATIONS["cells"]
FAMILIES = RESULTS["families"]
CONTROLS = RESULTS["controls"]
#: the letters of the names in the frozen page, by group of the results
GROUPS = {"fatal_guards": "G", "families": "SMVRUXP", "controls": "C"}


def _milliseconds(value: int | None) -> str:
    if value is None:
        return "-"
    return f"{value / 1e9:,.0f}" if value >= 100e9 else f"{value / 1e9:.1f}"


def _percent(value: float) -> str:
    return f"{100 * value:.0f}"


#: the columns of the tables in RESULTS.md: the field of a cell and how it is written
COLUMNS = {
    "Found": ("share_of_prompts_found", _percent),
    "Evicted": ("evicted_blocks", "{:,}".format),
    "Unused for": ("eviction_age_p50_ps", _milliseconds),
    "In use": ("share_of_the_pool_in_use", _percent),
    "Empty": ("share_of_empty_slots", lambda value: f"{100 * value:.1f}"),
    "Waiting": ("share_of_time_with_a_wait", _percent),
    "Preempted": ("preemptions", "{:,}".format),
    "Lost": ("lost_tokens", "{:,}".format),
    "Computed again": ("rewritten_tokens", "{:,}".format),
    "TTFT p50": ("ttft_p50_ps", _milliseconds),
    "TTFT p99": ("ttft_p99_ps", _milliseconds),
    "Longest gap": ("longest_gap_ps", _milliseconds),
}


def test_every_frozen_check_has_an_answer():
    assert RESULTS["study_id"] == EXPECTATIONS["study_id"] == STUDY.name
    assert RESULTS["tasks"] == EXPECTATIONS["tasks"]
    assert RESULTS["calibration_claim"] is EXPECTATIONS["calibration_claim"] is False
    assert RESULTS["status"] == "PASS"
    page = _read("expectations.md")
    for group, letters in GROUPS.items():
        answers = RESULTS[group]
        assert set(answers) == set(re.findall(rf"^- `([{letters}]\d)`", page, re.MULTILINE))
        for name, answer in answers.items():
            assert answer["checks"], name
            assert answer["passed"] is True, name
            assert all(value is True for value in answer["checks"].values()), name
        assert RESULTS["summary"][group] == f"{len(answers)}/{len(answers)}"


def test_every_cell_refusal_and_change_was_tried():
    for name in (item for item in FAMILIES if item[0] in "SMVR"):
        assert FAMILIES[name]["checks"].keys() == CELLS.keys(), name
    assert CONTROLS["C2"]["checks"].keys() == CELLS.keys()
    noticed = EXPECTATIONS["cells_that_notice"]
    assert set(CONTROLS["C1"]["checks"]) == set(noticed["newest_first"])
    assert set(CONTROLS["C2"]["cells_that_differ"]) == set(noticed["late_releases"])
    assert set(FAMILIES["U1"]["checks"]) == set(EXPECTATIONS["unchanged_cells"])
    for name, frozen in (("X1", "refusals"), ("X2", "mutations")):
        assert set(FAMILIES[name]["checks"]) == set(EXPECTATIONS[frozen])
        assert all(FAMILIES[name]["messages"][text] for text in EXPECTATIONS[frozen])
    # nobody had to look for a wrong number
    assert FAMILIES["M1"]["other_values"] == {}
    most = Fraction(EXPECTATIONS["at_most_share_of_the_step_sink"])
    assert RESULTS["provenance"]["share_of_the_step_sink"] <= most


def test_the_measured_cells_are_the_frozen_ones():
    assert RESULTS["cells"].keys() == CELLS.keys()
    for name, measured in RESULTS["cells"].items():
        frozen = CELLS[name]["predicted"]
        told = frozen["statistics"]
        span_ps = told["ended_at_ps"] - told["started_at_ps"]
        assert (measured["steps"], measured["time_ps"]) == (frozen["steps"], span_ps)
        for field in (
            "evicted_blocks",
            "preemptions",
            "lost_tokens",
            "rewritten_tokens",
            "refound_tokens",
        ):
            assert measured[field] == told[field], (name, field)
        assert measured["ttft_p50_ps"] == told["ttft_ps"]["p50"]
        assert measured["ttft_p99_ps"] == told["ttft_ps"]["p99"]
        assert measured["longest_gap_ps"] == told["inter_token_ps"]["max"]
        found = Fraction(frozen["engine"]["admitted"][2], frozen["prompt_tokens"])
        assert measured["share_of_prompts_found"] == pytest.approx(float(found), abs=1e-4)
        empty = Fraction(**told["fragmentation"])
        assert measured["share_of_empty_slots"] == pytest.approx(float(empty), abs=1e-4)
        waited = Fraction(told["blocked_ps"], span_ps)
        assert measured["share_of_time_with_a_wait"] == pytest.approx(float(waited), abs=1e-4)


@pytest.mark.parametrize("name", ["tenants-6", "chunks-256", "mixed-15000", "block-256"])
def test_the_predictor_gives_the_frozen_numbers(name):
    assert _program("predict").predict(CELLS[name], EXPECTATIONS) == CELLS[name]["predicted"]


def test_the_statistics_still_refuse_what_the_study_tried():
    assert _program("refusals").messages() == FAMILIES["X1"]["messages"]


def test_the_page_names_the_frozen_files_and_the_results_it_describes():
    page = _read("RESULTS.md")
    for name in ("expectations.json", "expectations.md", "predict.py", "results.json"):
        assert hashlib.sha256(_read(name).encode("utf-8")).hexdigest() in page, name
    assert RESULTS["fatal_guards"]["G1"]["freeze_commit"] in page
    for group in GROUPS:
        for name in RESULTS[group]:
            assert f"| `{name}` " in page, name


def test_the_tables_of_the_page_show_the_measured_cells():
    shown, columns = set(), []
    for line in _read("RESULTS.md").splitlines():
        first, *rest = [item.strip() for item in line.strip("|").split("|")]
        name = first.strip("`")
        if first == "Cell":
            columns = rest
        elif line.startswith("| `") and name in RESULTS["cells"]:
            cell = RESULTS["cells"][name]
            told = [write(cell[field]) for field, write in map(COLUMNS.__getitem__, columns)]
            assert rest == told, name
            shown.add(name)
    assert shown == set(RESULTS["cells"])
