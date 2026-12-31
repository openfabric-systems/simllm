"""The tracked results of the arm-isolation study against its frozen values.

The study needs the native simulator. This test does not: it reads the tracked files, so a
result that no longer answers a frozen check, or a time that differs from its closed form,
fails in every CI job.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

STUDY = Path(__file__).parents[1] / "examples" / "fixed_cost_arm_isolation_v1"
GROUPS = ("fatal_guards", "families", "behavioral_relations", "refusal_controls")


def _read(name: str) -> str:
    return (STUDY / name).read_text(encoding="utf-8")


EXPECTATIONS = json.loads(_read("expectations.json"))
RESULTS = json.loads(_read("results.json"))
FAMILIES = RESULTS["families"]


def _late_ps(placement: str) -> int:
    """What the four exchanges of a step may round up to; a ring ends exactly."""

    workload = EXPECTATIONS["workload"]
    exchanges = 2 * workload["num_layers"] if placement == "engine-per-node" else 0
    return exchanges * workload["all_to_all_rounding_ps"]


def test_every_frozen_check_has_an_answer():
    assert RESULTS["tasks"] == EXPECTATIONS["tasks"]
    assert RESULTS["calibration_claim"] is EXPECTATIONS["calibration_claim"] is False
    for group in ("fatal_guards", "behavioral_relations", "refusal_controls"):
        assert set(RESULTS[group]) == set(EXPECTATIONS[group])
    frozen = re.findall(r"^- `([ICPMO]\d)`", _read("expectations.md"), re.MULTILINE)
    assert set(FAMILIES) == set(frozen)
    for group in GROUPS:
        for name, answer in RESULTS[group].items():
            assert answer["checks"], name
            assert answer["passed"] is all(value is True for value in answer["checks"].values())
        passed = sum(answer["passed"] for answer in RESULTS[group].values())
        assert RESULTS["summary"][group] == f"{passed}/{len(RESULTS[group])}"


def test_only_the_control_that_the_freeze_contradicts_failed():
    """R10 would refuse the deduction that M3 and B5 run, so no code can meet all three."""

    failed = {
        name for group in GROUPS for name, answer in RESULTS[group].items() if not answer["passed"]
    }
    assert failed == {"R10"}
    assert RESULTS["status"] == "PASS except R10, which M3 of the same freeze contradicts"
    [replacement] = RESULTS["after_the_freeze"].values()
    assert replacement["passed"] is True and all(replacement["checks"].values())
    assert "R10" in _read("RESULTS.md").split("## Verdict")[1].split("## ")[0]


def test_an_arm_adds_its_fixed_cost_and_nothing_else():
    adds = EXPECTATIONS["isolation"]["arm_adds_ps"]
    steps = FAMILIES["I2"]["step_ps"]
    frozen = {}
    for cell in EXPECTATIONS["isolation"]["cells"]:
        name = (
            f"{cell['placement']}-{cell['phase']}-{cell['network']}-{cell['gbps']}g"
            f"-{cell['nvlink'] // 10**9}"
        )
        frozen[name] = cell
        late_ps = steps[name]["off"] - cell["off_step_ps"]
        assert 0 <= late_ps <= _late_ps(cell["placement"]), name
    assert set(frozen) < set(steps)
    for name, by_arm in steps.items():
        [placement] = [one for one in adds if name.startswith(one)]
        for short, envelope in zip(("intra", "cross"), EXPECTATIONS["envelopes"], strict=False):
            for arm, added_ps in adds[placement][envelope].items():
                assert by_arm[f"{short}-{arm}"] - by_arm["off"] == added_ps, (name, short, arm)


def test_the_coupled_rate_adds_what_was_frozen():
    adds = EXPECTATIONS["isolation"]["arm_adds_ps"]
    for placement, phases in EXPECTATIONS["coupled"].items():
        for phase, wanted in phases.items():
            off_ps = FAMILIES["I2"]["step_ps"][f"{placement}-{phase}-rnic-nn-fluid-400g-450"]["off"]
            coupled = FAMILIES["C1"]["step_ps"][f"{placement}-{phase}"]
            for short, envelope in zip(("intra", "cross"), adds[placement], strict=True):
                for arm, added_ps in adds[placement][envelope].items():
                    assert coupled[f"{short}-{arm}"] - off_ps == added_ps + wanted["rate_adds_ps"]


def test_a_deducted_ring_costs_what_was_frozen():
    frozen = EXPECTATIONS["propagation"]
    rings = FAMILIES["P2"]["ring_beyond_its_bytes_ps"]
    for source, widths in frozen["deduplicated_ring"].items():
        for width, wanted in widths.items():
            assert rings[source][width] == {
                "per_round": [wanted["total_per_round_ps"]],
                "per_collective": [wanted["total_per_collective_ps"]],
            }
    for placement, steps in frozen["deduplicated_steps_400g_fluid_ps"].items():
        for how in ("per_round", "per_collective"):
            for source, arm in (("local", "lower"), ("provisional", "upper")):
                step_ps = FAMILIES["P2"]["step_ps"][f"{placement}-{source}-{how}"]
                assert 0 <= step_ps - steps[how][arm] <= _late_ps(placement)
    anchor = frozen["measured_8_byte_all_reduce"]["simulated_ps_400g"]
    assert FAMILIES["P4"]["all_reduce_ps"]["per_round"] == {
        network: [time_ps] for network, time_ps in anchor.items()
    }


def test_the_measured_envelope_takes_its_frozen_steps():
    frozen = EXPECTATIONS["envelopes"]["cross-node-fixed-cost-measured-v1"]["step_ps"]
    assert FAMILIES["M3"]["step_ps"] == {
        f"{network}-{gbps}g": columns
        for network, rates in frozen.items()
        for gbps, columns in rates.items()
    }


def test_the_page_names_the_frozen_files_and_the_results_it_describes():
    page = _read("RESULTS.md")
    for name in ("expectations.json", "expectations.md", "results.json"):
        assert hashlib.sha256(_read(name).encode("utf-8")).hexdigest() in page, name
    for digest in RESULTS["fatal_guards"]["G1"]["freeze_lf_sha256"].values():
        assert digest in page
    for name in (*RESULTS["fatal_guards"], *FAMILIES):
        assert f"| `{name}` " in page, name
