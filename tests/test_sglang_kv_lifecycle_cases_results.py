"""The tracked results of the KV study of a live SGLang engine against its frozen values.

The study needs SGLang and vLLM. This test needs neither: it reads the tracked files, so a
result that no longer answers a frozen check fails in every CI job. It also plays some cells
again with the model of the scheduler.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

EXAMPLES = Path(__file__).parents[1] / "examples"
STUDY = EXAMPLES / "sglang_kv_lifecycle_cases_v1"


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


PREDICT = _program("predict")
with pytest.MonkeyPatch.context() as _patch:
    # the programs of a study know each other by their short names
    _patch.setitem(sys.modules, "predict", PREDICT)
    WHAT_IF = _program("what_if")
EXPECTATIONS = json.loads(_read("expectations.json"))
RESULTS = json.loads(_read("results.json"))
CELLS = EXPECTATIONS["cells"]
FAMILIES = RESULTS["families"]
CONTROLS = RESULTS["controls"]
#: vLLM in the cells that its own study ran
LANDED = json.loads(
    (EXAMPLES / "vllm_kv_lifecycle_cases_v1" / "results.json").read_text(encoding="utf-8")
)["cells"]
#: the letters of the names in the frozen page, by group of the results
GROUPS = {"fatal_guards": "G", "families": "ELVIDWORXP", "controls": "C"}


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
    for name in (item for item in FAMILIES if item[0] in "ELVI"):
        assert FAMILIES[name]["checks"].keys() == CELLS.keys(), name
    for name, frozen in (
        ("D1", "same_stream"),
        ("D2", "same_requests"),
        ("W1", "vllm_cells"),
        ("O1", "off_path_cells"),
        ("R1", "refusals"),
        ("X1", "mutations"),
    ):
        assert set(FAMILIES[name]["checks"]) == set(EXPECTATIONS[frozen]), name
    assert all(all(said) for said in FAMILIES["R1"]["messages"].values())
    assert all(FAMILIES["X1"]["messages"].values())
    noticed = EXPECTATIONS["cells_that_notice"]
    assert CONTROLS["C1"]["cells"] == {name: len(cells) for name, cells in noticed.items()}
    assert set(RESULTS["fatal_guards"]["G2"]["checks"]) == set(
        EXPECTATIONS["locked_files_lf_sha256"]
    )
    # nobody had to look for a wrong number
    assert FAMILIES["E5"]["other_values"] == FAMILIES["I1"]["differences"] == {}
    assert FAMILIES["W1"]["differs"] == {}
    most = Fraction(EXPECTATIONS["at_most_share_of_the_step_sink"])
    assert 0 < RESULTS["provenance"]["share_of_the_step_sink"] <= most


def test_the_measured_cells_are_the_frozen_ones():
    assert RESULTS["cells"].keys() == CELLS.keys()
    for name, measured in RESULTS["cells"].items():
        frozen = CELLS[name]["predicted"]
        told = frozen["statistics"]
        span_ps = told["ended_at_ps"] - told["started_at_ps"]
        assert (measured["steps"], measured["time_ps"]) == (frozen["steps"], span_ps), name
        for field in ("preemptions", "lost_tokens", "rewritten_tokens"):
            assert measured[field] == told[field], (name, field)
        assert measured["evicted_tokens"] == frozen["engine"]["evicted_tokens"], name
        assert measured["computed_twice"] == frozen["computed_twice"], name
        assert measured["ttft_p50_ps"] == told["ttft_ps"]["p50"], name
        assert measured["ttft_p99_ps"] == told["ttft_ps"]["p99"], name
        assert measured["longest_gap_ps"] == told["inter_token_ps"]["max"], name
        for field, share in {
            "share_of_prompts_found": Fraction(
                frozen["engine"]["hit_tokens"][0], frozen["prompt_tokens"]
            ),
            "share_of_empty_slots": Fraction(**told["fragmentation"]),
            "share_of_time_with_a_wait": Fraction(told["blocked_ps"], span_ps),
        }.items():
            assert measured[field] == pytest.approx(float(share), abs=1e-6), (name, field)


@pytest.mark.parametrize(
    "name", ["tenants-8@16", "base@1", "mixed-12000@16+mixed", "base@256", "waves@64"]
)
def test_the_model_gives_the_frozen_numbers(name):
    cell = PREDICT.for_sglang(EXPECTATIONS, name)
    assert PREDICT.predict(cell, PREDICT.landed()) == CELLS[name]["predicted"]


def test_the_page_names_the_frozen_files_and_the_results_it_describes():
    page = _read("RESULTS.md")
    for name in ("expectations.json", "expectations.md", "predict.py", "results.json"):
        assert hashlib.sha256(_read(name).encode("utf-8")).hexdigest() in page, name
    assert RESULTS["fatal_guards"]["G1"]["freeze_commit"] in page
    for group in GROUPS:
        for name in RESULTS[group]:
            assert f"| `{name}` " in page, name


# The tables of the page


def _milliseconds(value: int) -> str:
    return f"{value / 1e9:,.0f}" if value >= 100e9 else f"{value / 1e9:.1f}"


def _percent(value: float) -> str:
    return f"{100 * value:.0f}"


#: the columns of the tables in RESULTS.md: the field of a cell and how it is written
COLUMNS: dict[str, tuple[str, Callable[[Any], str]]] = {
    "Found": ("share_of_prompts_found", _percent),
    "Evicted": ("evicted_tokens", lambda value: f"{value / 1000:.1f}"),
    "Computed twice": ("computed_twice", "{:,}".format),
    "Empty": ("share_of_empty_slots", lambda value: f"{100 * value:.1f}"),
    "Waiting": ("share_of_time_with_a_wait", _percent),
    "Preempted": ("preemptions", "{:,}".format),
    "Computed again": ("rewritten_tokens", "{:,}".format),
    "TTFT p50": ("ttft_p50_ps", _milliseconds),
    "TTFT p99": ("ttft_p99_ps", _milliseconds),
    "Longest gap": ("longest_gap_ps", _milliseconds),
}


def _vllm(workload: str, block_tokens: int = 16) -> dict[str, Any] | None:
    """What vLLM did with a workload, in this study or in its own."""

    here = RESULTS["vllm_cells"].get(f"{workload}@{block_tokens}")
    if here is not None:
        return here
    landed = EXPECTATIONS["workloads"][workload]["like"]
    if block_tokens != 16:
        landed = f"block-{block_tokens}"
    if landed not in LANDED:
        return None
    return LANDED[landed] | {"evicted_tokens": LANDED[landed]["evicted_blocks"] * block_tokens}


def _sides(kind: str, name: str) -> Iterator[dict[str, Any] | None]:
    """Yield the cells whose numbers share a field of a table.

    The name of the first column says which ones they are. A cell comes as the rule and the
    name of the cell.
    """

    workload, _, page = name.partition("@")
    page = page or "16"
    yield _vllm(workload, int(page))
    yield RESULTS["cells"].get(f"{workload}@{page}")
    if kind == "Workload":
        yield RESULTS["cells"].get(f"{workload}@1")
    elif kind == "Long prompt":
        yield RESULTS["cells"].get(f"{workload}@16+mixed")
    elif kind == "Changed rule":
        (rule,) = (rule for rule, names in WHAT_IF.CHANGES.items() if name in names)
        yield WHAT_IF.play(name, rule)


#: how many rows the tables have by the name of their first column
ROWS = {"Workload": 33, "Long prompt": 5, "Changed rule": 9, "Page": 6}


def test_the_tables_of_the_page_show_the_measured_cells():
    shown, kind, columns = dict.fromkeys(ROWS, 0), "", []
    for line in _read("RESULTS.md").splitlines():
        first, *rest = [item.strip() for item in line.strip("|").split("|")]
        if first in ROWS:
            kind, columns = first, rest
        elif not line.startswith("|"):
            kind = ""
        elif kind and line.startswith("| `"):
            sides = list(_sides(kind, first.strip("`")))
            told = [
                " / ".join(
                    "-" if side is None or field not in side else write(side[field])
                    for side in sides
                )
                for field, write in map(COLUMNS.__getitem__, columns)
            ]
            assert rest == told, (kind, first)
            shown[kind] += 1
    assert shown == ROWS
