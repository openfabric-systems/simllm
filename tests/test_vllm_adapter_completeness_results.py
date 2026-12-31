"""The tracked results of the vLLM adapter completeness study against its frozen values.

The study itself needs the pinned vLLM and the native simulator. This test needs neither:
it reads the tracked files, so a result that no longer answers a frozen check, or a time
that differs from its closed form, fails in every CI job.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

STUDY = Path(__file__).parents[1] / "examples" / "vllm_adapter_completeness_v1"


def _read(name: str) -> str:
    return (STUDY / name).read_text(encoding="utf-8")


EXPECTATIONS = json.loads(_read("expectations.json"))
RESULTS = json.loads(_read("results.json"))


def _short(names: list[str]) -> set[str]:
    return {name.split("_", 1)[0] for name in names}


def test_every_frozen_check_has_a_passing_result():
    families = set(re.findall(r"\b[HSMT]\d\b", _read("expectations.md")))
    assert RESULTS["tasks"] == EXPECTATIONS["tasks"]
    assert set(RESULTS["fatal_guards"]) == _short(EXPECTATIONS["fatal_guards"])
    assert set(RESULTS["behavioral_relations"]) == _short(EXPECTATIONS["behavioral_relations"])
    assert set(RESULTS["refusal_controls"]) == _short(EXPECTATIONS["refusal_controls"])
    assert set(RESULTS["families"]) == families

    assert RESULTS["status"] == "PASS"
    assert RESULTS["calibration_claim"] is EXPECTATIONS["calibration_claim"] is False
    for group in ("fatal_guards", "families", "behavioral_relations", "refusal_controls"):
        answers = RESULTS[group]
        assert RESULTS["summary"][group] == f"{len(answers)}/{len(answers)}"
        for name, answer in answers.items():
            assert answer["checks"], name
            assert answer["passed"] is True, name
            assert all(value is True for value in answer["checks"].values()), name


def test_the_recorded_times_equal_their_frozen_closed_forms():
    observed = RESULTS["families"]
    keys = ("tp", "rate_gbps", "profile", "step_ps", "completed_ps")
    assert [{key: cell[key] for key in keys} for cell in observed["T1"]["cells"]] == [
        {key: cell[key] for key in keys} for cell in EXPECTATIONS["goal_trace"]["cells"]
    ]

    long = EXPECTATIONS["goal_trace"]["long_trace"]
    for key in ("step_ps", "completed_ps", "operations", "messages"):
        assert observed["T7"][key] == long[key]
    assert observed["T7"]["completed_ps"] == long["steps"] * long["step_ps"]

    assert observed["S1"]["requests"] == {
        name: cell["requests"] for name, cell in EXPECTATIONS["virtual_stats"]["cells"].items()
    }


def test_the_page_names_the_frozen_files_and_the_results_it_describes():
    page = _read("RESULTS.md")
    for name in ("expectations.json", "expectations.md", "results.json"):
        assert hashlib.sha256(_read(name).encode("utf-8")).hexdigest() in page, name
    for digest in RESULTS["fatal_guards"]["G1"]["freeze_lf_sha256"].values():
        assert digest in page
    for name in (*RESULTS["fatal_guards"], *RESULTS["families"]):
        assert f"| `{name}` " in page, name
