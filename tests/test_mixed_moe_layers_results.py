"""The tracked results of the mixed layers study against its frozen values.

The study needs the native simulator, vLLM and SGLang. This test needs none of them: it reads
the tracked files, so a result that no longer answers a frozen check fails in every CI job.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

STUDY = Path(__file__).parents[1] / "examples" / "mixed_moe_layers_v1"


def _read(name: str) -> str:
    return (STUDY / name).read_text(encoding="utf-8")


EXPECTATIONS = json.loads(_read("expectations.json"))
RESULTS = json.loads(_read("results.json"))
FAMILIES = RESULTS["families"]
#: the letters of the names in the frozen page, by group of the results
GROUPS = {
    "fatal_guards": "G",
    "families": "INECWLVO",
    "behavioral_relations": "B",
    "refusal_controls": "R",
}


def test_every_frozen_check_has_an_answer():
    assert RESULTS["tasks"] == EXPECTATIONS["tasks"]
    assert RESULTS["calibration_claim"] is EXPECTATIONS["calibration_claim"] is False
    page = _read("expectations.md")
    for group, letters in GROUPS.items():
        answers = RESULTS[group]
        assert set(answers) == set(re.findall(rf"^- `([{letters}]\d)`", page, re.MULTILINE))
        for name, answer in answers.items():
            assert answer["checks"], name
            assert answer["passed"] is all(value is True for value in answer["checks"].values())
        passed = sum(answer["passed"] for answer in answers.values())
        assert RESULTS["summary"][group] == f"{passed}/{len(answers)}"


def test_one_check_failed_in_each_of_two_families():
    failed = {
        (group, name): [check for check, held in answer["checks"].items() if not held]
        for group in GROUPS
        for name, answer in RESULTS[group].items()
        if not answer["passed"]
    }
    assert failed == {
        ("families", "I1"): ["bytes that a rank sends, all-to-all"],
        ("families", "N2"): ["steps that end with a computation"],
    }
    assert RESULTS["status"] == "PASS except one check each of I1 and N2"
    for answer in RESULTS["after_the_freeze"].values():
        assert answer["passed"] is True and all(answer["checks"].values())


def test_the_two_misses_concern_the_cells_that_the_page_names():
    network = EXPECTATIONS["network"]
    reducing = [name for name in network["cells"] if name.split()[1].startswith("reducing")]
    cells = {"all-to-all": len(reducing), "all-gather": len(network["cells"]) - len(reducing)}
    assert FAMILIES["I1"]["cells"] == cells

    # the direct rendering has no prediction for the all-to-all on the packet network
    steps = len(network["cells"]) * 4 - len(reducing) * 2
    exact, short = FAMILIES["N2"]["steps"]
    assert exact + short == steps
    # a trace that ends with a computation has one tensor rank and a dense tail
    ends_dense = [name for name in network["cells"] if "tp1" in name and name.endswith("tail")]
    assert 0 < short <= 4 * len(ends_dense)
    assert 0 < FAMILIES["N2"]["largest_difference_ps"] < 1_000


def test_the_factors_of_the_approximations_are_the_frozen_ones():
    assert FAMILIES["N3"]["too_long_and_too_short"] == {
        name: [
            round(row["every_layer_routed_no_shared_expert"] / row["mixed_ps"], 3),
            round(row["mixed_ps"] / row["every_layer_dense"], 3),
        ]
        for name, row in EXPECTATIONS["network"]["approximations_rnic_nn_fluid_400"].items()
    }


def test_the_page_names_the_frozen_files_and_the_results_it_describes():
    page = _read("RESULTS.md")
    for name in ("expectations.json", "expectations.md", "results.json"):
        assert hashlib.sha256(_read(name).encode("utf-8")).hexdigest() in page, name
    for digest in RESULTS["fatal_guards"]["G1"]["freeze_lf_sha256"].values():
        assert digest in page
    for name in (*RESULTS["fatal_guards"], *FAMILIES):
        assert f"| `{name}` " in page, name


def test_the_page_shows_the_times_of_the_engines():
    page = _read("RESULTS.md")
    live = EXPECTATIONS["live"]
    before = live["vllm_before"]
    assert len(live["engines"]) == 10 and len(before) == 3
    for engine, prompts in live["engines"].items():
        model, gpu = engine.split()
        if gpu == "h100":
            first_ps, later_ps = prompts["32"]
            old = f"{before[model]['32'][1] / 1e9:,.3f}" if model in before else "refused"
            assert f"| {first_ps / 1e9:,.3f} | {later_ps / 1e9:,.3f} | {old} |" in page, model
