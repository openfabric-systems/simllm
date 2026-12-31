"""Run or check the study of TRAF-15.

    python run_study.py --output-root DIR [--check]

It needs the network simulator and the trace converter built from the pinned
submodule (``SIMLLM_HTSIM_RNIC`` and ``SIMLLM_TXT2BIN``). The simulator has to be the
build with the composed network card, because the flow sessions need it. The programs
run side by side.

``--check`` runs everything again and compares with the tracked ``results.json``,
except for ``provenance``, which describes the machine.

Two expectations of the freeze are wrong, each for one graph. They are scored as they
were frozen, so they fail; ``after_the_freeze`` holds what happens instead.
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

from study_io import EXPECTED, REPOSITORY, STUDY, verdict

if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from examples.vllm_adapter_completeness_v1.run_study import (
    failures,
    git,
    git_text,
    lf_sha256,
    pinned_builds_guard,
)

SCHEMA = "simllm-dependency-dag-projection-results-v1"
FREEZE_COMMIT = "90aa0f743b996b0279c512299883c85c0e3c39d7"
FREEZE_LF_SHA256 = {
    "expectations.json": "54fdc62b44e1c132a4e1b01f3c36d6c5a984e35da2757ad29037644e76852517",
    "expectations.md": "a52c8d2137fb827a416b736df19255772b4cc95081ed2257f5f5e213398d82dd",
}
LANES = ("layers", "graphs", "refusals")
#: every run of the off path, and the order that it names
OFF_PATH = {"before": None, "now": None, "named": "causal-levels", "dependencies": "dependencies"}
#: the expectations that failed, and the one graph for which each of them is wrong
MISSED = {
    ("families", "R3"): ["graph-18 unmarked"],
    ("refusal_controls", "R1"): ["collective-and-computation-in-a-level"],
}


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
    if "artifact_order" in (folder / "simllm/backends/step_sink.py").read_text("utf-8"):
        raise RuntimeError("the freeze commit already has the feature")
    return folder


def run_programs(root: Path) -> dict[str, dict[str, Any]]:
    """Start every program at once, wait for all, and return what the lanes answered."""

    commands = {lane: ["lanes.py", lane, str(root / lane)] for lane in LANES}
    before = code_before(root / "code-before")
    for name, order in OFF_PATH.items():
        code = before if name == "before" else REPOSITORY
        commands[f"off-path-{name}"] = [
            "off_path.py", str(code), str(root / f"off-path-{name}"), *([order] if order else [])
        ]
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


def same_steps(old: Path, new: Path) -> dict[str, Any]:
    """The same steps with the same records and files from two runs of the off path."""

    reports = [
        {path.stem: path.read_bytes() for path in folder.glob("*.json") if path.stem != "said"}
        for folder in (old, new)
    ]
    checks = {name: text == reports[1].get(name) for name, text in reports[0].items()}
    return verdict(checks | {"same-names": reports[0].keys() == reports[1].keys()})


def refusals_in_todays_words(root: Path, controls: dict[str, Any]) -> None:
    """Add to R1 and R2 what the code of the freeze commit says."""

    before, now = (
        json.loads((root / f"off-path-{name}" / "said.json").read_text(encoding="utf-8"))
        for name in ("before", "now")
    )
    as_named, with_the_order = controls["R1"]["checks"], controls["R2"]["checks"]
    for name in as_named:
        # an operation before its predecessor used to end in a KeyError
        expected = now[name] if name in EXPECTED["cases"] else "KeyError"
        as_named[name] = as_named[name] and before[name] == expected
    for name in with_the_order:
        with_the_order[name] = with_the_order[name] and now[name].startswith(before[name])
    controls |= {"R1": verdict(as_named), "R2": verdict(with_the_order)}


# The whole study


def status_of(result: dict[str, Any], groups: dict[str, dict[str, Any]]) -> str:
    failed = {
        (group, name): [check for check, passed in one["checks"].items() if not passed]
        for group, found in groups.items()
        for name, one in found.items()
        if not one["passed"]
    }
    if any(group == "fatal_guards" for group, _ in failed):
        return "VOID"
    if not failed:
        return "PASS"
    if failed == MISSED:
        missed = " and ".join(f"{group} {name}" for group, name in MISSED)
        return f"PASS except {missed}, which are wrong for one graph each"
    return "FAIL"


def evaluate(root: Path) -> dict[str, Any]:
    root.mkdir(parents=True)
    freeze, (builds, digests) = freeze_guard(), pinned_builds_guard()
    answers = run_programs(root)
    merged: dict[str, dict[str, Any]] = {}
    for group in ("families", "behavioral_relations", "refusal_controls", "after_the_freeze"):
        merged[group] = {}
        for answer in answers.values():
            merged[group] |= answer.get(group, {})
    for name, (old, new) in {
        "O1": ("before", "now"),
        "O2": ("now", "named"),
        "O3": ("now", "dependencies"),
    }.items():
        merged["families"][name] = same_steps(root / f"off-path-{old}", root / f"off-path-{new}")
    refusals_in_todays_words(root, merged["refusal_controls"])
    bounds = [answer["sanity_bounds"] for answer in answers.values() if "sanity_bounds" in answer]
    outside = sum(one["outside"] for one in bounds)
    result = {
        "schema": SCHEMA,
        "study_id": EXPECTED["study_id"],
        "tasks": EXPECTED["tasks"],
        "calibration_claim": False,
        "fatal_guards": {"G1": freeze, "G2": locked_files_guard(), "G3": builds},
        **merged,
        "sanity_bounds": {
            "floor-and-ceiling": verdict(
                {"no step outside": outside == 0}, steps=sum(one["steps"] for one in bounds)
            )
        },
        "provenance": {"native_sha256": digests, "python": platform.python_version()},
    }
    groups = {name: result[name] for name in ("fatal_guards", *merged, "sanity_bounds")}
    result["summary"] = {
        name: f"{sum(one['passed'] for one in group.values())}/{len(group)}"
        for name, group in groups.items()
    }
    result["status"] = status_of(result, groups)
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
