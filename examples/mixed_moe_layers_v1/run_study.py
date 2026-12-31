"""Run or check the study of TRAF-34, VLLM-25 and SGL-18.

    python run_study.py --output-root DIR --vllm-python PYTHON --sglang-python PYTHON [--check]

It needs the network simulator and the trace converter built from the pinned submodule
(``SIMLLM_HTSIM_RNIC`` and ``SIMLLM_TXT2BIN``) and an interpreter for each of the pinned
frameworks. The first one also needs the transformers library. SGLang puts its sockets
into ``TMPDIR``, which therefore has to be a short path. No device is used.

``--check`` runs everything again and compares with the tracked ``results.json``, except
for ``provenance``, which describes the machine.

Two statements of the freeze are not exact. They are scored as they were frozen, so one
check of each fails, and ``after_the_freeze`` holds what is true instead.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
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

SCHEMA = "simllm-mixed-moe-layers-results-v1"
FREEZE_COMMIT = "e64d8237693473345847044eaf3c127f2f4e47a0"
FREEZE_LF_SHA256 = {
    "expectations.json": "01366fbb905cc4b8ef37b951ae3b01da78a1cb73dad8236209e19024ac9d1880",
    "expectations.md": "b23a7389d995056db7d56de83c7206d5a65360cbe75520f1d8af8e3fc1404bfa",
}
#: for each program its interpreter, its script, whose packages it runs, and its lane
PROGRAMS = {
    "network": ("own", "lanes.py", None, "network"),
    "dims": ("own", "lanes.py", None, "dims"),
    "adapter": ("own", "lanes.py", None, "adapter"),
    "refusals": ("own", "refusals.py", None, None),
    "off-path-before": ("own", "off_path.py", "before", None),
    "off-path-now": ("own", "off_path.py", "now", None),
    "off-path-mixed": ("own", "off_path.py", "now", None),
    "reference": ("vllm", "reference_model.py", "now", None),
    "vllm-model": ("vllm", "pinned_vllm.py", "now", "model"),
    "vllm-engines": ("vllm", "pinned_vllm.py", "now", "engines"),
    "vllm-before": ("vllm", "pinned_vllm.py", "before", "before"),
    "vllm-off-path-before": ("vllm", "pinned_vllm.py", "before", "off-path"),
    "vllm-off-path-now": ("vllm", "pinned_vllm.py", "now", "off-path"),
    "sglang-model": ("sglang", "pinned_sglang.py", "now", "model"),
    "sglang-engines": ("sglang", "pinned_sglang.py", "now", "engines"),
    "sglang-off-path-before": ("sglang", "pinned_sglang.py", "before", "off-path"),
    "sglang-off-path-now": ("sglang", "pinned_sglang.py", "now", "off-path"),
}
#: a program of the frameworks takes a few gigabytes, and ``network`` starts more itself
PROGRAMS_AT_ONCE = 6
#: a framework runs in this process, offline and without a word to its makers
ENGINE_SETTINGS = {
    "HF_HUB_OFFLINE": "1",
    "TORCHDYNAMO_DISABLE": "1",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_LOGGING_LEVEL": "ERROR",
    "VLLM_NO_USAGE_STATS": "1",
}
#: the expectations that failed, and the check of each that is wrong
MISSED = {
    ("families", "I1"): ["bytes that a rank sends, all-to-all"],
    ("families", "N2"): ["steps that end with a computation"],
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
    if (folder / "simllm/compute/mixed.py").exists():
        raise RuntimeError("the freeze commit already has the feature")
    return folder


def run_programs(root: Path, pythons: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Run every program, a few at a time, and return what they answered."""

    code = {"before": code_before(root / "code-before"), "now": REPOSITORY}
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("SIMLLM_VLLM_", "VLLM_"))}

    def run(name: str) -> int:
        python, script, packages, lane = PROGRAMS[name]
        arguments = [str(code[packages])] if packages else []
        arguments += [lane] if lane else []
        arguments += [str(root / name)]
        arguments += ["mixed"] if name == "off-path-mixed" else []
        with open(root / f"{name}.log", "wb") as log:
            return subprocess.run(
                [pythons[python], str(STUDY / script), *arguments],
                env=clean if python == "own" else clean | ENGINE_SETTINGS,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode

    with ThreadPoolExecutor(PROGRAMS_AT_ONCE) as pool:
        returned = dict(zip(PROGRAMS, pool.map(run, PROGRAMS), strict=True))
    failed = [name for name, status in returned.items() if status]
    if failed:
        logs = "\n".join(
            (root / f"{name}.log").read_text(encoding="utf-8", errors="replace")[-2000:]
            for name in failed
        )
        raise SystemExit(f"void: these programs did not finish: {', '.join(failed)}\n{logs}")
    return {
        name: json.loads((root / name / "answer.json").read_text(encoding="utf-8"))
        for name in PROGRAMS
        if "off-path" not in name
    }


def same_files(
    old: Path, new: Path, keep: Callable[[str], bool] = lambda name: True
) -> dict[str, Any]:
    """The same files with the same bytes, by the word that their names begin with."""

    before, now = (
        {
            path.relative_to(folder).as_posix(): path.read_bytes()
            for path in folder.rglob("*")
            if path.is_file() and path.name != "answer.json" and keep(path.name)
        }
        for folder in (old, new)
    )
    parts = defaultdict(list)
    for name in sorted(before.keys() | now.keys()):
        parts[re.split("[-/]", name)[0]].append(before.get(name) == now.get(name))
    return verdict(
        {part: all(same) for part, same in parts.items()}, files=sum(map(len, parts.values()))
    )


def off_path(root: Path) -> dict[str, dict[str, Any]]:
    """The family O, where the new form has dense dims or routed ones."""

    before, now, mixed = (root / f"off-path-{name}" for name in ("before", "now", "mixed"))

    def dense(name: str) -> bool:
        return "-dense-" in name

    engines = {
        f"{framework} {model}": passed
        for framework in ("vllm", "sglang")
        for model, passed in same_files(
            root / f"{framework}-off-path-before", root / f"{framework}-off-path-now"
        )["checks"].items()
    }
    return {
        "O1": same_files(before, now),
        # the stand-in engine reads its own geometry
        "O2": same_files(now, mixed, lambda name: not (dense(name) or name.startswith("streams"))),
        "O3": same_files(now, mixed, dense),
        "O4": verdict(engines),
    }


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
        return f"PASS except one check each of {' and '.join(name for _, name in MISSED)}"
    return "FAIL"


def evaluate(root: Path, pythons: dict[str, str]) -> dict[str, Any]:
    root.mkdir(parents=True)
    freeze, (builds, digests) = freeze_guard(), pinned_builds_guard()
    answers = run_programs(root, pythons)
    merged: dict[str, dict[str, Any]] = {}
    for group in ("families", "behavioral_relations", "refusal_controls", "after_the_freeze"):
        merged[group] = {}
        for answer in answers.values():
            merged[group] |= answer.get(group, {})
    merged["families"] |= {
        "E1": verdict(
            {
                f"{framework} {name}": passed
                for framework in ("vllm", "sglang")
                for name, passed in answers[f"{framework}-model"]["families"]["E1"][
                    "checks"
                ].items()
            }
        ),
        **off_path(root),
    }
    versions = {name: answers[f"{name}-model"]["version"] for name in ("vllm", "sglang")}
    bounds = [answer["sanity_bounds"] for answer in answers.values() if "sanity_bounds" in answer]
    outside = sum(one["outside"] for one in bounds)
    result = {
        "schema": SCHEMA,
        "study_id": EXPECTED["study_id"],
        "tasks": EXPECTED["tasks"],
        "calibration_claim": False,
        "fatal_guards": {
            "G1": freeze,
            "G2": locked_files_guard(),
            "G3": builds,
            "G4": verdict(
                {
                    name: version == EXPECTED["pinned_frameworks"][name]
                    for name, version in versions.items()
                },
                versions=versions,
            ),
        },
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
    parser.add_argument("--vllm-python", required=True, help="has the pinned vLLM")
    parser.add_argument("--sglang-python", required=True, help="has the pinned SGLang")
    parser.add_argument("--check", action="store_true", help="compare with results.json")
    arguments = parser.parse_args()
    pythons = {
        "own": sys.executable, "vllm": arguments.vllm_python, "sglang": arguments.sglang_python
    }
    # the same types that a file gives back
    result = json.loads(
        json.dumps(evaluate(arguments.output_root.resolve(), pythons), sort_keys=True)
    )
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
