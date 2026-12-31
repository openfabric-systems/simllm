"""The tracked results of the dependency-graph study against its frozen values.

The study needs the native simulator. This test does not: it reads the tracked files, so a
result that no longer answers a frozen check fails in every CI job.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

STUDY = Path(__file__).parents[1] / "examples" / "dependency_dag_projection_v1"


def _read(name: str) -> str:
    return (STUDY / name).read_text(encoding="utf-8")


EXPECTATIONS = json.loads(_read("expectations.json"))
RESULTS = json.loads(_read("results.json"))
FAMILIES = RESULTS["families"]
GROUPS = ("fatal_guards", "families", "behavioral_relations", "refusal_controls")


def test_every_frozen_check_has_an_answer():
    assert RESULTS["tasks"] == EXPECTATIONS["tasks"]
    assert RESULTS["calibration_claim"] is EXPECTATIONS["calibration_claim"] is False
    for group in ("fatal_guards", "behavioral_relations", "refusal_controls"):
        assert set(RESULTS[group]) == {name.split("_", 1)[0] for name in EXPECTATIONS[group]}
    families, _, _ = _read("expectations.md").partition("## Directions")
    assert set(FAMILIES) == set(re.findall(r"^- `([LUDRSNO]\d)`", families, re.MULTILINE))
    for group in GROUPS:
        for name, answer in RESULTS[group].items():
            assert answer["checks"], name
            assert answer["passed"] is all(value is True for value in answer["checks"].values())
        passed = sum(answer["passed"] for answer in RESULTS[group].values())
        assert RESULTS["summary"][group] == f"{passed}/{len(RESULTS[group])}"


def test_two_checks_failed_and_each_for_one_graph():
    failed = {
        (group, name): [check for check, held in answer["checks"].items() if not held]
        for group in GROUPS
        for name, answer in RESULTS[group].items()
        if not answer["passed"]
    }
    assert failed == {
        ("families", "R3"): ["graph-18 unmarked"],
        ("refusal_controls", "R1"): ["collective-and-computation-in-a-level"],
    }
    assert RESULTS["status"].startswith("PASS except families R3 and refusal_controls R1")
    for answer in RESULTS["after_the_freeze"].values():
        assert answer["passed"] is True and all(answer["checks"].values())


def test_the_graph_that_was_wrong_waits_less_than_a_packet_slot():
    frozen = EXPECTATIONS["random"]["graphs"][18]
    assert frozen["needs_a_session"] == {"rnic-nn-fluid": False, "rnic-nn": False}
    later_ps = FAMILIES["R3"]["later_than_alone_ps"]
    unmarked = {name: ps for name, ps in later_ps.items() if name.endswith(" unmarked")}
    assert unmarked == {"graph-18 unmarked": 42_240}
    slot_ps = (4_096 + 64) * 8_000 // EXPECTATIONS["random"]["gbps"]
    assert unmarked["graph-18 unmarked"] < slot_ps == 83_200
    assert f"{frozen['own_queue_ps']['rnic-nn'] + 42_240:,} ps" in _read("RESULTS.md")


def test_running_the_levels_in_order_would_overstate_the_step():
    ratios = RESULTS["behavioral_relations"]["B6"]["in_levels_over_step"]
    wanted = {
        f"{name} {experts} experts": round(in_levels_ps / step_ps, 4)
        for name, rows in EXPECTATIONS["uneven"]["steps"].items()
        for experts, step_ps, in_levels_ps in rows
        if experts > 4
    }
    # four places do not show the 3 ps by which a fluid exchange may end later
    assert ratios == wanted


def test_the_page_names_the_frozen_files_and_the_results_it_describes():
    page = _read("RESULTS.md")
    for name in ("expectations.json", "expectations.md", "results.json"):
        assert hashlib.sha256(_read(name).encode("utf-8")).hexdigest() in page, name
    for digest in RESULTS["fatal_guards"]["G1"]["freeze_lf_sha256"].values():
        assert digest in page
    for name in (*RESULTS["fatal_guards"], *FAMILIES):
        assert f"| `{name}` " in page, name
