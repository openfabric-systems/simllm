"""Run or check the study of TRAF-38, TRAF-49 and TRAF-99.

    python run_study.py --output-root DIR [--check]

It needs the network simulator and the trace converter built from the pinned
submodule (``SIMLLM_HTSIM_RNIC`` and ``SIMLLM_TXT2BIN``). The programs run side by
side.

``--check`` runs everything again and compares with the tracked ``results.json``,
except for ``provenance``, which describes the machine.

The freeze contradicts itself in one place. R10 asks to refuse a deduction for every
envelope whose arms change places once their whole transport is deducted, and the
measured envelope, which M3 and B5 run with a deduction, is one of them. R10 is scored
as it was frozen, so it fails; ``after_the_freeze`` holds the rule that was built.
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import subprocess
import sys
import tarfile
from itertools import product
from pathlib import Path
from typing import Any

from study_io import EXPECTED, FIVE_ARMS, REPOSITORY, STUDY, verdict

if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from examples.vllm_adapter_completeness_v1.run_study import (
    failures,
    git,
    git_text,
    lf_sha256,
    pinned_builds_guard,
)

SCHEMA = "simllm-fixed-cost-arm-isolation-results-v1"
FREEZE_COMMIT = "5b95490fd2533208925c857372af84d970d7732e"
FREEZE_LF_SHA256 = {
    "expectations.json": "d273971a2568ad90714a2969cbe2d740b2bb6261687071d40b356e203119f9c3",
    "expectations.md": "773ee1b4230f14b7a2db6d9b777fd9e7ac3426dffaf99eb0bb59b846612159f5",
}
LANES = ("isolation", "propagation", "envelopes", "refusals")
#: contradicted by another expectation of the same freeze
CONTRADICTED = "R10"
WORKLOAD = EXPECTED["workload"]
RATES = tuple(f"{gbps}g" for gbps in WORKLOAD["link_rates_gbps"])
LOCAL_RATES = tuple(str(rate // 10**9) for rate in WORKLOAD["nvlink_bytes_per_second"])


# Guards


def freeze_guard() -> dict[str, Any]:
    folder = STUDY.relative_to(REPOSITORY).as_posix()
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", FREEZE_COMMIT, "HEAD"], cwd=REPOSITORY, check=False
    )
    touched = git_text(
        "diff-tree", "--no-commit-id", "--name-only", "-r", FREEZE_COMMIT
    ).splitlines()
    return verdict(
        {
            "strict_ancestor": ancestor.returncode == 0
            and git_text("rev-parse", "HEAD") != FREEZE_COMMIT,
            "expectations_only": bool(touched)
            and all(name.startswith(f"{folder}/expectations.") for name in touched),
            "unchanged_since": all(
                digest
                == lf_sha256((STUDY / name).read_bytes())
                == lf_sha256(git("show", f"{FREEZE_COMMIT}:{folder}/{name}"))
                for name, digest in FREEZE_LF_SHA256.items()
            ),
            "clean_tree": not git_text("status", "--porcelain"),
        },
        freeze_commit=FREEZE_COMMIT,
        freeze_lf_sha256=FREEZE_LF_SHA256,
        files_in_the_freeze=touched,
    )


def locked_files_guard() -> dict[str, Any]:
    return verdict(
        {
            name: lf_sha256((REPOSITORY / name).read_bytes()) == digest
            for name, digest in EXPECTED["locked_files_lf_sha256"].items()
        }
    )


# The programs


def code_before(folder: Path) -> Path:
    """The packages of the freeze commit."""

    with tarfile.open(fileobj=io.BytesIO(git("archive", FREEZE_COMMIT, "simllm"))) as archive:
        archive.extractall(folder)
    if "collective_endpoint_rate" in (folder / "simllm/backends/step_sink.py").read_text("utf-8"):
        raise RuntimeError("the freeze commit already has the feature")
    return folder


def run_programs(root: Path) -> dict[str, dict[str, Any]]:
    """Start every program at once, wait for all, and return what the lanes answered."""

    commands = {lane: ["lanes.py", lane, str(root / lane)] for lane in LANES}
    commands |= {
        "off-path-before": ["off_path.py", str(code_before(root / "code-before"))],
        "off-path-now": ["off_path.py", str(REPOSITORY)],
        "off-path-named": ["off_path.py", str(REPOSITORY)],
    }
    for name in ("before", "now", "named"):
        commands[f"off-path-{name}"].append(str(root / f"off-path-{name}"))
    commands["off-path-named"].append("--name-the-defaults")
    processes = {}
    for name, (script, *arguments) in commands.items():
        with open(root / f"{name}.log", "wb") as log:
            processes[name] = subprocess.Popen(
                [sys.executable, str(STUDY / script), *arguments],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    failed = [name for name, process in processes.items() if process.wait()]
    if failed:
        logs = "\n".join(
            (root / f"{name}.log").read_text(encoding="utf-8", errors="replace")[-2000:]
            for name in failed
        )
        raise SystemExit(f"void: these programs did not finish: {', '.join(failed)}\n{logs}")
    return {
        lane: json.loads((root / lane / "answer.json").read_text(encoding="utf-8"))
        for lane in LANES
    }


def same_files(before: Path, now: Path) -> dict[str, Any]:
    """Families O1 and O2: the same files with the same bytes from two off paths."""

    old, new = (
        {path.stem: path.read_bytes() for path in folder.glob("*.txt")} for folder in (before, now)
    )
    steps = [name for name in old if name.startswith("step-")]
    return verdict(
        {
            "same-names": old.keys() == new.keys(),
            "refusals": bool(old["refusals"]) and old["refusals"] == new["refusals"],
        }
        | {
            placement: any(name.startswith(f"step-{placement}-") for name in steps)
            and all(
                old[name] == new.get(name)
                for name in steps
                if name.startswith(f"step-{placement}-")
            )
            for placement in EXPECTED["placements"]
        },
        steps=len(steps),
        messages=len(json.loads(old["refusals"])),
    )


# Directions


def relations(families: dict[str, Any]) -> dict[str, Any]:
    steps = families["I2"]["step_ps"]
    coupled = families["C1"]["step_ps"]
    rings = families["P2"]["ring_beyond_its_bytes_ps"]
    exchanges = families["P2"]["exchange_surcharge_ps"]
    measured = families["M3"]["step_ps"]

    all_local = steps[f"one-node-tp8-prefill-{WORKLOAD['profiles'][0]}-400g-450"]
    longer = coupled["one-node-tp8-prefill"]["intra-lower"] / all_local["off"]

    def gains(slow: str, fast: str) -> list[int]:
        """How much each arm gains when one rate is faster."""

        return [steps[slow][name] - steps[fast][name] for name in FIVE_ARMS]

    b2, b3 = {}, {}
    for name in steps:
        cell, _, nvlink = name.rpartition("-")
        if nvlink == LOCAL_RATES[0]:
            gained = gains(name, f"{cell}-{LOCAL_RATES[1]}")
            network_decides = name.startswith(("two-nodes", "eight-nodes"))
            b2[cell] = len(set(gained)) == 1 and (gained[0] == 0) == network_decides
        if f"-{RATES[0]}-" in name:
            gained = gains(name, name.replace(f"-{RATES[0]}-", f"-{RATES[1]}-"))
            stays_local = name.startswith("one-node")
            b3[name] = len(set(gained)) == 1 and (gained[0] == 0) == stays_local

    overstated = {
        width: hows["per_collective"][0] / hows["per_round"][0]
        for width, hows in rings["provisional"].items()
    }
    apart = {
        f"{cell}-{how or 'plain'}": columns[f"upper{how}"] - columns[f"lower{how}"]
        for (cell, columns), how in product(
            measured.items(), ("", "_deduplicated_per_round")
        )
    }
    return {
        "B1": verdict(
            {
                "coupled": round(longer, 3) == 1.718,
                "declared": all_local["intra-lower"] == all_local["off"],
            },
            coupled_over_off=round(longer, 4),
        ),
        "B2": verdict(b2),
        "B3": verdict(b3),
        "B4": verdict(
            {
                "rings": {width: round(ratio, 3) for width, ratio in overstated.items()}
                == {"2": 1.148, "4": 1.416, "8": 1.525},
                "exchanges": bool(exchanges)
                and all(hows["per_round"] == hows["per_collective"] for hows in exchanges.values()),
            },
            overstated_by_width={width: round(ratio, 4) for width, ratio in overstated.items()},
        ),
        "B5": verdict({name: gap_ps == 106_612_028 for name, gap_ps in apart.items()}),
    }


# The whole study


def evaluate(root: Path) -> dict[str, Any]:
    root.mkdir(parents=True)
    freeze, (builds, digests) = freeze_guard(), pinned_builds_guard()
    answers = run_programs(root)
    guards = {"G1": freeze, "G2": locked_files_guard(), "G3": builds}
    families = {
        name: found for lane in LANES for name, found in answers[lane].get("families", {}).items()
    }
    families["O1"] = same_files(root / "off-path-before", root / "off-path-now")
    families["O2"] = same_files(root / "off-path-now", root / "off-path-named")
    result = {
        "schema": SCHEMA,
        "study_id": EXPECTED["study_id"],
        "tasks": EXPECTED["tasks"],
        "calibration_claim": False,
        "fatal_guards": guards,
        "families": families,
        "behavioral_relations": relations(families),
        "refusal_controls": answers["refusals"]["refusal_controls"],
        "after_the_freeze": answers["refusals"]["after_the_freeze"],
        "provenance": {"native_sha256": digests, "python": platform.python_version()},
    }
    groups = {
        name: result[name]
        for name in ("fatal_guards", "families", "behavioral_relations", "refusal_controls")
    }
    result["summary"] = {
        name: f"{sum(one['passed'] for one in group.values())}/{len(group)}"
        for name, group in groups.items()
    }
    failed = {name for group in groups.values() for name, one in group.items() if not one["passed"]}
    failed |= {name for name, one in result["after_the_freeze"].items() if not one["passed"]}
    if not all(guard["passed"] for guard in guards.values()):
        result["status"] = "VOID"
    elif failed == {CONTRADICTED}:
        result["status"] = f"PASS except {CONTRADICTED}, which M3 of the same freeze contradicts"
    else:
        result["status"] = "FAIL"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, required=True, help="a new folder outside")
    parser.add_argument("--check", action="store_true", help="compare with results.json")
    arguments = parser.parse_args()
    # the same types that a file gives back
    result = json.loads(json.dumps(evaluate(arguments.output_root.resolve()), sort_keys=True))
    (arguments.output_root / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"status": result["status"], **result["summary"]}, indent=2))
    for line in failures(result):
        print("failed:", line)
    if not result["status"].startswith("PASS"):
        raise SystemExit(1)
    if arguments.check:
        tracked = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))
        for one in (result, tracked):
            one.pop("provenance")
        if result != tracked:
            raise SystemExit("this run differs from the tracked results.json")
        print("CHECK_OK")


if __name__ == "__main__":
    main()
