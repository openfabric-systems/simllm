"""The tracked results of the KV study by layers against its frozen values.

The study needs two builds of vLLM. This test needs none: it reads the tracked files, so a
result that no longer answers a frozen check fails in every CI job. It also computes the
frozen numbers again.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

STUDY = Path(__file__).parents[1] / "examples" / "vllm_layer_kv_service_v1"


def _read(name: str) -> str:
    return (STUDY / name).read_text(encoding="utf-8")


EXPECTATIONS = json.loads(_read("expectations.json"))
RESULTS = json.loads(_read("results.json"))
CELLS = EXPECTATIONS["cells"]
FAMILIES = RESULTS["families"]
#: the letters of the names in the frozen page, by group of the results
GROUPS = {"fatal_guards": "G", "families": "ITBRP", "controls": "C"}


def test_every_frozen_check_has_an_answer():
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
    for name in ("I2", "I3", "I4", "I5", "T1", "T2", "T3", "B1", "B2"):
        assert FAMILIES[name]["checks"].keys() == CELLS.keys(), name
    assert RESULTS["controls"]["C2"]["checks"].keys() == CELLS.keys()
    native = {name for name, cell in CELLS.items() if cell["native"]}
    assert FAMILIES["I1"]["checks"].keys() == native
    assert FAMILIES["I1"]["calls"] == sum(
        2 * CELLS[name]["shape"]["layers"] * CELLS[name]["predicted"]["steps"] for name in native
    )
    assert FAMILIES["B3"]["checks"].keys() == {
        f"{name} {detail}" for name in EXPECTATIONS["detail_cells"] for detail in ("v1", "v2")
    }
    for name, frozen in (("R1", "refusals"), ("R2", "mutations")):
        assert list(FAMILIES[name]["checks"]) == sorted(EXPECTATIONS[frozen])
        assert all(FAMILIES[name]["messages"][text] for text in EXPECTATIONS[frozen])
    speed, seconds = EXPECTATIONS["speed"], RESULTS["provenance"]["seconds_of_the_runtime"]
    assert seconds["before"] >= speed["at_least_times_faster"] * seconds["now"]
    assert seconds["larger"] <= speed["at_most_times_longer"] * seconds["now"]


def test_the_measured_cells_are_the_frozen_ones():
    assert RESULTS["cells"].keys() == CELLS.keys()
    for name, measured in RESULTS["cells"].items():
        frozen = CELLS[name]["predicted"]
        assert (measured["steps"], measured["accesses"]) == (frozen["steps"], frozen["accesses"])
        assert measured["bytes_written"] == sum(frozen["write_bytes"])
        assert measured["bytes_read"] == sum(frozen["read_bytes"])
        write_ps, read_ps = sum(frozen["write_ps"]), sum(frozen["read_ps"])
        assert measured["time_now_ps"] - measured["time_before_ps"] == write_ps
        assert measured["time_of_kv_ps"] == write_ps + read_ps
        assert measured["largest_ttft_added_ps"] == max(frozen["ttft_added_ps"].values())


def test_the_predictor_gives_the_frozen_numbers():
    command = [sys.executable, "-B", str(STUDY / "predict.py")]
    answer = subprocess.run(command, capture_output=True, text=True, check=True)
    assert f"{len(CELLS)} cells: these are the frozen numbers" in answer.stdout


def test_the_page_names_the_frozen_files_and_the_results_it_describes():
    page = _read("RESULTS.md")
    for name in ("expectations.json", "expectations.md", "predict.py", "results.json"):
        assert hashlib.sha256(_read(name).encode("utf-8")).hexdigest() in page, name
    assert RESULTS["fatal_guards"]["G1"]["freeze_commit"] in page
    for group in GROUPS:
        for name in RESULTS[group]:
            assert f"| `{name}` " in page, name


def test_the_page_shows_the_measured_numbers():
    page = _read("RESULTS.md")
    for name, row in RESULTS["cells"].items():
        cells = [
            f"`{name}`",
            f"{row['steps']}",
            f"{row['accesses']:,}",
            f"{row['bytes_written'] / 1e6:,.1f}",
            f"{row['bytes_read'] / 1e6:,.1f}",
            f"{row['time_before_ps'] / 1e9:,.3f}",
            f"{(row['time_now_ps'] - row['time_before_ps']) / 1e6:,.3f}",
            f"{row['largest_share_of_kv_in_a_step']:.1%}",
        ]
        assert f"| {' | '.join(cells)} |" in page, name
