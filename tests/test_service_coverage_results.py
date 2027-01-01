"""The tracked results of the coverage study against its frozen values and its page.

The study missed nine of its families. So this test holds the answers of the scored run as
they are: a check that did not pass may not turn into one that did. It also computes again
what the page says about the decode tables after the run. The prefill tables take longer to
build, and ``test_external_pass_parts.py`` has their held-out passes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import pytest

STUDY = Path(__file__).parents[1] / "examples" / "deploy_service_coverage_v1"
GROUPS = ("fatal_guards", "families", "controls")
MISSED = {"H2", "H5", "H6", "H7", "H8", "F1", "N1", "N3", "N4"}
BALANCED, SKEWED = "deepseek-decode", "deepseek-decode-skewed"
#: the families that count the held-out passes of a coverage
HELD_OUT = {BALANCED: "H1", SKEWED: "H2", "deepseek-prefill": "H3", "qwen-prefill": "H4"}
WIDTHS = ("8", "16", "32", "64", "128")


def _read(name: str) -> str:
    return (STUDY / name).read_text(encoding="utf-8")


EXPECTATIONS = json.loads(_read("expectations.json"))
RESULTS = json.loads(_read("results.json"))
FAMILIES = RESULTS["families"]


@cache
def _after_the_run() -> ModuleType:
    """Import the analysis, and the frozen predictions that it knows by their short name."""

    modules = {}
    with pytest.MonkeyPatch.context() as patch:
        for name in ("predict", "after_the_run"):
            spec = importlib.util.spec_from_file_location(
                f"{STUDY.name}_{name}", STUDY / f"{name}.py"
            )
            modules[name] = importlib.util.module_from_spec(spec)
            patch.setitem(sys.modules, name, modules[name])
            # a dataclass looks for its module by name
            sys.modules[spec.name] = modules[name]
            spec.loader.exec_module(modules[name])
    return modules["after_the_run"]


@cache
def _tables() -> list[list[list[str]]]:
    """The tables of the page with their headings, and without the lines below those."""

    tables: list[list[list[str]]] = [[]]
    for line in _read("RESULTS.md").splitlines():
        if not line.startswith("|"):
            if tables[-1]:
                tables.append([])
        elif not line.startswith("| ---"):
            tables[-1].append([item.strip(" `*") for item in line[1:-1].split("|")])
    return [table for table in tables if table]


def _table(*heading: str) -> list[list[str]]:
    """The rows of the only table whose heading starts with these words."""

    ((_, *rows),) = (table for table in _tables() if table[0][: len(heading)] == [*heading])
    return rows


def _numbers(text: str) -> list[float]:
    """The numbers of a sentence, without those in the names of the models."""

    text = re.sub(r"Qwen3-32B|DeepSeek-V3", "", text)
    return [float(one.replace(",", "")) for one in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)]


def test_every_frozen_check_has_the_answer_of_the_scored_run() -> None:
    assert RESULTS["study_id"] == EXPECTATIONS["study_id"] == STUDY.name
    assert RESULTS["tasks"] == EXPECTATIONS["tasks"] == ["DEPLOY-4", "DEPLOY-5"]
    assert RESULTS["calibration_claim"] is EXPECTATIONS["calibration_claim"] is False
    assert RESULTS["status"] == "FAIL"
    for group in GROUPS:
        answers = RESULTS[group]
        assert answers.keys() == EXPECTATIONS[group].keys()
        for name, answer in answers.items():
            assert answer["checks"], name
            assert answer["passed"] is all(answer["checks"].values()), name
        missed = {name for name, answer in answers.items() if not answer["passed"]}
        assert missed == (MISSED if group == "families" else set())
        assert RESULTS["summary"][group] == f"{len(answers) - len(missed)}/{len(answers)}"


def test_the_answers_follow_from_the_frozen_limits() -> None:
    frozen = EXPECTATIONS["families"]
    for name in HELD_OUT.values():
        answer, limit = FAMILIES[name], frozen[name]
        reached = 100 * answer["within_15_percent"] >= limit["at_least_percent"] * answer["passes"]
        assert answer["passed"] is reached, name
    for name, count in (("H5", "too_long"), ("H6", "within_5_points")):
        answer, limit = FAMILIES[name], frozen[name]
        reached = 100 * answer[count] >= limit["at_least_percent"] * answer["passes"]
        assert answer["passed"] is reached is False, name
    for name, (answered, boxes) in FAMILIES["H8"]["answered_of"].items():
        low, high, count = frozen["H8"]["between"][name]
        assert boxes == count
        assert FAMILIES["H8"]["checks"][name] is (low <= answered <= high), name
    for name, widths in EXPECTATIONS["planner"].items():
        for width, expected in widths.items():
            found = FAMILIES["N1"]["planner"][name][width]["tokens_per_second_per_gpu"]
            due = expected["tokens_per_second_per_gpu"]
            near = abs(found - due) * 100 <= frozen["N1"]["within_percent"] * due
            assert FAMILIES["N1"]["checks"][f"{name}, {width} GPUs"] is near, (name, width)
    low, high = frozen["N2"]["between"]
    assert low <= FAMILIES["N2"]["ratio"] <= high


def test_the_page_names_the_frozen_files_and_the_results_it_describes() -> None:
    page = _read("RESULTS.md")
    for name in ("expectations.json", "expectations.md", "predict.py", "results.json"):
        assert hashlib.sha256(_read(name).encode("utf-8")).hexdigest() in page, name
    assert RESULTS["fatal_guards"]["G1"]["freeze_commit"] in page
    said = {name: verdict for name, verdict, _ in _table("check", "")}
    assert said == {
        name: "pass" if answer["passed"] else "fail"
        for group in GROUPS
        for name, answer in RESULTS[group].items()
    }


def test_the_tables_of_the_page_show_the_scored_numbers() -> None:
    rows = {name: rest for name, *rest in _table("coverage", "held-out passes")}
    assert rows.keys() == HELD_OUT.keys()
    for name, told in rows.items():
        answer = FAMILIES[HELD_OUT[name]]
        assert told == [
            f"{answer['passes']}",
            f"{answer['within_15_percent']}",
            f"{answer['median_error_percent']:.1f} %",
            f"{answer['largest_error_percent']:.1f} %",
            "{} of {}".format(*FAMILIES["H8"]["answered_of"][name]),
        ], name
    ((_, *widths), *rows) = next(table for table in _tables() if table[0][1] == "2 GPUs")
    for name, *told in rows:
        measured = RESULTS["observed"]["blind_passes_by_width"][name]
        assert told == [
            f"{one['lowest_percent']:+.1f} to {one['highest_percent']:+.1f}" if one else "-"
            for one in (measured.get(width.removesuffix(" GPUs")) for width in widths)
        ], name


def test_the_page_says_what_every_missed_check_expected_and_found() -> None:
    def share(name: str, count: str) -> float:
        return round(100 * FAMILIES[name][count] / FAMILIES[name].get("passes", 168), 1)

    frozen = EXPECTATIONS["families"]
    expected, planner = EXPECTATIONS["planner"][SKEWED], FAMILIES["N1"]["planner"][SKEWED]
    due = {name: _numbers(text) for name, text, _ in _table("check", "what was expected")}
    assert due == {
        "H2": [frozen["H2"]["at_least_percent"], 15],
        "H5": [frozen["H5"]["at_least_percent"], 2],
        "H6": [frozen["H6"]["at_least_percent"], 5],
        "H7": [15, 16, 64, 64],
        "H8": frozen["H8"]["between"][SKEWED][:2],
        "F1": [
            frozen["F1"]["rows"],
            frozen["F1"]["at_least_percent"],
            frozen["F1"]["within_percent"],
            frozen["F1"]["within_15_at_least_percent"],
            15,
        ],
        "N1": [
            expected["8"]["tokens_per_second_per_gpu"], 8,
            expected["32"]["tokens_per_second_per_gpu"], 32,
            frozen["N1"]["within_percent"],
        ],
        "N3": [
            round(frozen["N3"]["expected_ps"] / 1e9, 1), 72, frozen["N3"]["within_percent"]
        ],
        "N4": [
            round(frozen["N4"]["expected_ps"]["4"] / 1e9, 1), 4, frozen["N4"]["within_percent"]
        ],
    }
    found = {name: _numbers(text) for name, _, text in _table("check", "what was expected")}
    assert found == {
        "H2": [share("H2", "within_15_percent")],
        "H5": [share("H5", "too_long")],
        "H6": [share("H6", "within_5_points")],
        "H7": [
            number
            for width, batch, *_ in FAMILIES["H7"]["beyond_15_percent"][BALANCED]
            for number in (width, batch)
        ],
        "H8": [FAMILIES["H8"]["answered_of"][SKEWED][0]],
        "F1": [share("F1", "within_5_percent"), share("F1", "within_15_percent")],
        "N1": [planner[width]["tokens_per_second_per_gpu"] for width in ("8", "32")],
        "N3": [round(FAMILIES["N3"]["step_ps"] / 1e9, 1)],
        "N4": [round(FAMILIES["N4"]["prefill_ps"]["4"] / 1e9, 1)],
    }
    assert found.keys() == MISSED


def test_the_page_says_the_numbers_of_every_check() -> None:
    guards, controls, frozen = RESULTS["fatal_guards"], RESULTS["controls"], EXPECTATIONS
    limits = frozen["families"]
    blind = [cell for passes in frozen["predictions"].values() for cell in passes["blind"]]
    f = FAMILIES
    assert {name: _numbers(text) for name, _, text in _table("check", "")} == {
        "G1": [len(frozen["locked_files_lf_sha256"])],
        "G2": [],
        "G3": [guards["G3"]["passes"]],
        "G4": [round(min(guards["G4"]["smallest_ratio"].values()), 1)],
        "I1": [f["I1"]["predictions"], 18],
        "I2": [sum(f["I2"]["passes"].values())],
        "I3": [round(f["I3"]["largest_difference_ps"])],
        "I4": [sum(f["I4"]["boxes"].values()), frozen["tolerance_percent"]],
        "I5": [f["I5"]["changed_values"]],
        "I6": [sum(f["I6"]["calls"].values())],
        "I7": [len(f["I7"]["reasons"])],
        **{
            name: [
                f[name]["within_15_percent"],
                f[name]["passes"],
                15,
                round(f[name]["share_percent"], 1),
            ]
            for name in HELD_OUT.values()
        },
        "H5": [f["H5"]["too_long"], f["H5"]["passes"]],
        "H6": [f["H6"]["within_5_points"], f["H6"]["passes"], 5],
        "H7": [15],
        "H8": [],
        "F1": [
            f["F1"]["rows"],
            f["F1"]["within_5_percent"],
            5,
            f["F1"]["within_15_percent"],
            15,
            round(f["F1"]["largest_error_percent"], 1),
        ],
        "F2": [
            f["F2"]["passes"],
            round(f["F2"]["largest_error_percent"], 1),
            round(f["F2"]["median_error_percent"], 1),
        ],
        "N1": [limits["N1"]["within_percent"], float(f["N1"]["best_width"][BALANCED])],
        "N2": [
            # 0.555 in the results
            0.56,
            limits["N2"]["expected"],
            *limits["N2"]["between"],
        ],
        "N3": [
            72,
            round(f["N3"]["times_the_landed_estimate"], 2),
            round(100 * (f["N3"]["step_ps"] / limits["N3"]["expected_ps"] - 1), 1),
        ],
        "N4": [
            2,
            8,
            round(100 - 100 * f["N4"]["prefill_ps"]["4"] / limits["N4"]["expected_ps"]["4"], 1),
            4,
        ],
        "C1": [8, controls["C1"]["within_15_percent"], controls["C1"]["passes"], 15],
        "C2": [2, 128, controls["C2"]["within_15_percent"], controls["C2"]["passes"]],
    }
    assert len(blind) == f["H6"]["passes"] == sum(f[name]["passes"] for name in HELD_OUT.values())


def test_the_numbers_of_the_planner_are_the_expected_and_the_found_ones() -> None:
    def told(planner: dict, name: str) -> list[int]:
        return [planner[name][width]["tokens_per_second_per_gpu"] for width in WIDTHS]

    found = FAMILIES["N1"]["planner"]
    today = _after_the_run().planner()[SKEWED]
    rows = {name: [*map(_numbers, rest)] for name, *rest in _table("load", "8 GPUs")}
    assert rows == {
        name: [[number] for number in numbers]
        for name, numbers in {
            "balanced, expected": told(EXPECTATIONS["planner"], BALANCED),
            "balanced, found": told(found, BALANCED),
            "skewed, expected": told(EXPECTATIONS["planner"], SKEWED),
            "skewed, found with the frozen rule": told(found, SKEWED),
            "skewed, with the second condition": [today[int(width)][1] for width in WIDTHS],
        }.items()
    }


def test_the_second_condition_changes_nothing_for_the_balanced_load() -> None:
    today, scored = _after_the_run().planner()[BALANCED], FAMILIES["N1"]["planner"][BALANCED]
    assert {str(width): best for width, best in today.items()} == {
        width: (one["requests"], one["tokens_per_second_per_gpu"])
        for width, one in scored.items()
    }


def test_the_page_says_how_well_the_decode_rows_are_met() -> None:
    found = _after_the_run().parts((BALANCED, SKEWED))
    rows = {f"{name}, {part}": rest for name, part, *rest in _table("coverage", "part")}
    told = {name: rest for name, rest in rows.items() if name in found}
    # both loads have the same attention rows, and the page shows them once
    assert told.keys() == {f"{BALANCED}, attention", f"{BALANCED}, experts", f"{SKEWED}, experts"}
    assert found[f"{BALANCED}, attention"] == found[f"{SKEWED}, attention"]
    for name, rest in told.items():
        one = found[name]
        assert rest == [
            f"{one['rows']}",
            f"{one['median_percent']:.1f} %",
            f"{one['lowest_percent']:+.1f} to {one['highest_percent']:+.1f}",
            f"{one['beyond_15_percent']}",
        ], name
    falling = _after_the_run().falling_rows()
    page = " ".join(_read("RESULTS.md").split())
    even, skewed = falling["power_law_1.01_eplb"], falling["power_law_1.2"]
    assert (
        f"happens in {even['falling']} of {even['pairs']} pairs of neighbouring rows, by up to "
        f"{even['largest_fall_percent']:.0f} percent. With the skewed load it is "
        f"{skewed['falling']}, by up to {skewed['largest_fall_percent']:.0f}:"
    ) in page


def test_the_page_compares_the_parts_with_two_published_systems() -> None:
    module = _after_the_run()
    page = " ".join(_read("RESULTS.md").split())
    found = module.published_systems()
    sentences = {
        "SGLang": ("SGLang on 72 H100 needs", "the parts of 64 H200 add up to"),
        "DeepSeek": (
            "DeepSeek's own profile of 128 GPUs comes to",
            "the parts of 128 H200 add up to",
        ),
    }
    assert found.keys() == sentences.keys()
    longer = []
    for name, (system, parts) in sentences.items():
        steps = found[name]
        balanced = steps["power_law_1.01_eplb"]
        assert f"{system} {steps['published']} ms" in page
        assert f"{parts} {balanced} ms" in page
        longer += [steps[load] / balanced for load in module.EXPERT_LOADS]
    assert min(longer) == 1
    assert f"With the other loads the sums are up to {max(longer):.1f} times as long." in page


def test_the_page_says_which_loads_are_interpolated() -> None:
    assert _table("load of the experts") == [
        [
            load,
            f"{one['met']} of {one['held_out']}",
            "yes" if one["interpolates"] else "no",
            f"{one['compared']}",
            f"{one['beyond_15_percent']}",
            f"{one['largest_percent']:.1f} %",
        ]
        for load, one in _after_the_run().loads().items()
    ]
