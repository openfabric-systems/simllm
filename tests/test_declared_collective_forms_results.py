"""The tracked results of the declared-forms study against its frozen values.

The study needs the native simulator and, for one lane, the pinned vLLM. This test needs
neither: it reads the tracked files, so a result that no longer answers a frozen check, or a
time that differs from its closed form, fails in every CI job.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

STUDY = Path(__file__).parents[1] / "examples" / "declared_collective_forms_v1"


def _read(name: str) -> str:
    return (STUDY / name).read_text(encoding="utf-8")


EXPECTATIONS = json.loads(_read("expectations.json"))
RESULTS = json.loads(_read("results.json"))
FAMILIES = RESULTS["families"]


def _short(names: list[str]) -> set[str]:
    return {name.split("_", 1)[0] for name in names}


def test_every_frozen_check_has_a_passing_result():
    assert RESULTS["tasks"] == EXPECTATIONS["tasks"]
    assert set(RESULTS["fatal_guards"]) == _short(EXPECTATIONS["fatal_guards"])
    assert set(RESULTS["behavioral_relations"]) == _short(EXPECTATIONS["behavioral_relations"])
    assert set(RESULTS["refusal_controls"]) == _short(EXPECTATIONS["refusal_controls"])
    assert set(FAMILIES) == set(re.findall(r"\b[ENTVO]\d\b", _read("expectations.md")))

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
    forms = {
        f"tp{cell['tp']}-dp{cell['dp']}-{cell['sequence_parallelism']}": cell
        for cell in EXPECTATIONS["all_gather_forms"]
    }
    assert FAMILIES["E1"]["completed_ps"] == {
        name: cell["completed_ps"] for name, cell in forms.items()
    }
    assert FAMILIES["E2"]["messages"] == {name: cell["messages"] for name, cell in forms.items()}
    assert FAMILIES["E4"]["blocks_on_nodes"] == {
        name: {
            key: value for key, value in cell["blocks_on_nodes"].items() if key != "gpus_per_node"
        }
        for name, cell in forms.items()
        if "blocks_on_nodes" in cell
    }
    assert FAMILIES["E6"]["completed_ps"] == {
        f"dp{cell['dp']}-tokens{cell['tokens']}": {
            exchange: cell[exchange]
            for exchange in ("all_gather_reduce_scatter_ps", "all_to_all_ps")
        }
        for cell in EXPECTATIONS["against_the_pairwise_exchange"]["cells"]
    }
    assert FAMILIES["N2"]["completed_ps"] == {
        f"norms-tp{cell['tp']}-{cell['tokens']}": cell["completed_ps"]
        for cell in EXPECTATIONS["norm_region"]
    }
    assert FAMILIES["V1"]["network_ps_per_step"] == {
        f"{cell['architecture']}-tp{cell['tp']}-dp{cell['dp']}-{cell['sequence_parallelism']}": cell[
            "network_ps_per_step"
        ]
        for cell in EXPECTATIONS["vllm_adapter"]["cells"]
    }


def test_the_records_of_the_trace_end_at_their_closed_forms():
    trace = EXPECTATIONS["collective_trace"]
    for rate, wanted in trace["completed_ps"].items():
        found = FAMILIES["T1"]["completed_ps"][rate]
        for record, done, closed_form in zip(trace["records"], found, wanted, strict=True):
            rounding = trace["all_to_all_rounding_ps"] if record["op"] == "ALL_TO_ALLV" else 0
            assert 0 <= done - closed_form <= rounding, (rate, record["op"])


def test_the_page_names_the_frozen_files_and_the_results_it_describes():
    page = _read("RESULTS.md")
    for name in ("expectations.json", "expectations.md", "results.json"):
        assert hashlib.sha256(_read(name).encode("utf-8")).hexdigest() in page, name
    for digest in RESULTS["fatal_guards"]["G1"]["freeze_lf_sha256"].values():
        assert digest in page
    for name in (*RESULTS["fatal_guards"], *FAMILIES):
        assert f"| `{name}` " in page, name
