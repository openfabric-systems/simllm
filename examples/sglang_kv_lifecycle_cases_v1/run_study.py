"""Run or check the study of the KV cache of a live SGLang engine (CORE-3, SGL-9).

    python run_study.py --output-root DIR --sglang-python A --vllm-python B [--check]

A has SGLang at the commit that ``expectations.json`` names, and B has vLLM 0.27.1. Any build
of them will do, since a simulated worker takes the place of theirs. No device and no network
simulator is used. The engines take about forty minutes, twelve at once.

``--check`` runs everything again and compares with the tracked ``results.json``, except for
``provenance``, which has what belongs to the machine.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

import predict
import scoring

from examples.vllm_adapter_completeness_v1.run_study import (
    failures,
    git,
    git_text,
    lf_sha256,
    verdict,
)

SCHEMA = "simllm-sglang-kv-lifecycle-cases-results-v1"
FREEZE_COMMIT = "d836922dfee4967c5da486b209dec2680f6e0e89"
FREEZE_LF_SHA256 = {
    "expectations.json": "dc1de64d9dc131e93dc24c7ed385233b166ff0424a9d1e540ef5d33426e579e9",
    "expectations.md": "7580c0dc2966f5d8d07483bbf9b672cdbc8557105f39b671990e0050d4645d83",
    "predict.py": "36a539009e1b007056fe6b579bf9936cd893712e2144cc6a12fef4c063fb41b1",
}
EXPECTED, LANDED = scoring.EXPECTED, scoring.LANDED
#: one engine takes about a gigabyte and one processor
ENGINES_AT_ONCE = 12
#: a socket of SGLang has at most 107 characters in its name, and its own part has to fit
LONGEST_TEMPORARY_FOLDER = 60


# Guards


def is_ancestor(commit: str, other: str) -> bool:
    found = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, other], cwd=REPOSITORY, check=False
    )
    return found.returncode == 0


def freeze_guard() -> dict[str, Any]:
    folder = STUDY.relative_to(REPOSITORY).as_posix()
    touched = git_text(
        "diff-tree", "--no-commit-id", "--name-only", "-r", FREEZE_COMMIT
    ).splitlines()
    return verdict(
        {
            "strict_ancestor": is_ancestor(FREEZE_COMMIT, "HEAD")
            and git_text("rev-parse", "HEAD") != FREEZE_COMMIT,
            "expectations_only": sorted(touched)
            == [f"{folder}/{name}" for name in sorted(FREEZE_LF_SHA256)],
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
    )


def locked_files_guard() -> dict[str, Any]:
    return verdict(
        {
            name: lf_sha256((REPOSITORY / name).read_bytes()) == digest
            for name, digest in EXPECTED["locked_files_lf_sha256"].items()
        }
    )


def engine_guard(answers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Ask every engine that ran for its version and for its sources."""

    told: dict[str, list[dict[str, Any]]] = {"sglang": [], "vllm": []}
    for name, answer in answers.items():
        if "identity" in answer:
            told["vllm" if name.startswith("vllm/") else "sglang"].append(answer["identity"])
    versions = {engine: sorted({one["version"] for one in of}) for engine, of in told.items()}
    sources = {
        "sglang": EXPECTED["sglang_sources_sha256"],
        "vllm": LANDED["engine_sources_sha256"],
    }
    return verdict(
        {
            "SGLang names its commit": bool(versions["sglang"])
            and all(EXPECTED["sglang_commit"][:9] in one for one in versions["sglang"]),
            "vLLM has its version": versions["vllm"] == [LANDED["engine_version"]],
            "sources": all(
                one["sources_sha256"] == sources[engine]
                for engine, identities in told.items()
                for one in identities
            ),
        },
        versions=versions,
        engines={engine: len(of) for engine, of in told.items()},
    )


def code_before(folder: Path) -> dict[str, Any]:
    """Unpack the packages of the baseline commit, and say whether they are the right ones."""

    commit = EXPECTED["baseline_commit"]
    folder.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(git("archive", commit, "simllm"))) as archive:
        archive.extractall(folder, filter="data")
    return verdict(
        {
            "before_the_freeze": is_ancestor(commit, FREEZE_COMMIT),
            "without_the_feature": not (folder / "simllm/adapters/sglang/layer_kv.py").exists(),
        },
        baseline_commit=commit,
    )


# The runs


class Program(NamedTuple):
    """A program of this folder with its job. The longest ones start first."""

    python: str
    script: str
    job: dict[str, Any]
    steps: int = 0


def of_a_cell(cell: dict[str, Any]) -> dict[str, Any]:
    """Return what every engine has to know. It does not get to see what the study expects."""

    return {
        "cell": cell,
        "gaps": LANDED["gaps"],
        "model_config": LANDED["models"][cell["model"]],
        "gpu": LANDED["gpus"][cell["gpu"]],
        "packages": str(REPOSITORY),
    }


def engines(before: Path, sglang: str, vllm: str) -> dict[str, Program]:
    """Return every engine that runs, under the name of its folder."""

    programs = {}
    sources = {"engine_sources": list(EXPECTED["sglang_sources_sha256"])}
    for name, cell in scoring.CELLS.items():
        job = of_a_cell(predict.for_sglang(EXPECTED, name)) | sources
        steps = cell["predicted"]["steps"]
        programs[f"now/{name}"] = Program(
            sglang,
            "engine_arm.py",
            job | {"older_observer": False, "keep_stream": name == EXPECTED["mutation_cell"]},
            steps,
        )
        for arm in scoring.OFF_PATH_ARMS if name in EXPECTED["off_path_cells"] else ():
            packages = {"packages": str(before)} if arm == "before" else {}
            other = {"older_observer": True, "kv_service": arm == "with"}
            programs[f"{arm}/{name}"] = Program(
                sglang, "engine_arm.py", job | packages | other, steps
            )
    for name in dict.fromkeys(
        (*EXPECTED["vllm_cells"], *EXPECTED["same_stream"], *EXPECTED["same_requests"])
    ):
        job = of_a_cell(predict.for_vllm(EXPECTED, name))
        programs[f"vllm/{name}"] = Program(
            vllm,
            "vllm_arm.py",
            job
            | {
                "kv_rate_bps": job["gpu"]["kv_rate_bps"],
                "statistics": True,
                "engine_sources": list(LANDED["engine_sources_sha256"]),
            },
            scoring.CELLS[name]["predicted"]["steps"],
        )
    small = of_a_cell(predict.for_sglang(EXPECTED, EXPECTED["mutation_cell"]))
    for index, text in enumerate(EXPECTED["refusals"]):
        programs[f"refused/{index}"] = Program(sglang, "refusals.py", small | {"refusal": text})
    return programs


def run_programs(root: Path, programs: dict[str, Program]) -> dict[str, dict[str, Any]]:
    """Run every program, a few at a time, and return the answers."""

    clean = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("SIMLLM", "SGLANG", "VLLM", "PYTHON"))
    }

    def run(name: str) -> int:
        program, out = programs[name], root / name
        job = program.job | {"out": str(out)}
        out.mkdir(parents=True)
        if "model_config" in job:
            (out / "model").mkdir()
            (out / "model/config.json").write_text(
                json.dumps(job["model_config"]), encoding="utf-8"
            )
            job["model"] = str(out / "model")
        (out / "job.json").write_text(json.dumps(job), encoding="utf-8")
        with open(out / "log.txt", "wb") as log:
            return subprocess.run(
                [program.python, str(STUDY / program.script), str(out / "job.json")],
                cwd=out,
                env=clean | {"TMPDIR": temporary},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode

    names = sorted(programs, key=lambda name: -programs[name].steps)
    # SGLang leaves its sockets and some empty files in the temporary folder
    with tempfile.TemporaryDirectory(prefix="kv-") as temporary:
        if len(temporary) > LONGEST_TEMPORARY_FOLDER:
            raise SystemExit("TMPDIR has to be a short path, because SGLang puts sockets into it")
        with ThreadPoolExecutor(ENGINES_AT_ONCE) as pool:
            returned = dict(zip(names, pool.map(run, names), strict=True))
    stop_if_failed({name: root / name / "log.txt" for name in names if returned[name]})
    return {
        name: json.loads((root / name / "answer.json").read_text(encoding="utf-8"))
        for name in programs
    }


def ledgers(root: Path, before: Path) -> dict[str, Program]:
    """Return the programs that give the stream of the mutation cell to both ledgers."""

    stream = str(root / "now" / EXPECTED["mutation_cell"] / "stream.json")
    return {
        f"ledger/{arm}": Program(
            sys.executable,
            "ledger_arm.py",
            {"packages": str(packages), "stream": stream, "with_changes": arm == "now"},
        )
        for arm, packages in (("before", before), ("now", REPOSITORY))
    }


def run_landed_study(root: Path, vllm: str) -> str:
    """Let the study of vLLM check its results with today's packages. Return what it says."""

    log = root / "landed.log"
    with open(log, "wb") as stream:
        status = subprocess.run(
            [sys.executable, str(REPOSITORY / EXPECTED["landed_study"]), "--check"]
            + ["--output-root", str(root / "landed"), "--vllm-python", vllm],
            cwd=root,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
    told = log.read_text(encoding="utf-8", errors="replace")
    return told if status == 0 else f"ended with {status}"


def stop_if_failed(logs: dict[str, Path]) -> None:
    if logs:
        ends = "\n".join(
            f"{name}:\n{log.read_text(encoding='utf-8', errors='replace')[-2000:]}"
            for name, log in logs.items()
        )
        raise SystemExit(f"void: these programs did not finish: {', '.join(logs)}\n{ends}")


# The whole study


def arm_of(answers: dict[str, dict[str, Any]], arm: str) -> dict[str, dict[str, Any]]:
    """Return the answers of one arm under the names of their cells."""

    return {
        name.removeprefix(f"{arm}/"): answer
        for name, answer in answers.items()
        if name.startswith(f"{arm}/")
    }


def evaluate(root: Path, sglang: str, vllm: str) -> dict[str, Any]:
    root.mkdir(parents=True)
    freeze, before = freeze_guard(), root / "code-before"
    baseline = code_before(before)
    answers = run_programs(root, engines(before, sglang, vllm))
    ledger = run_programs(root, ledgers(root, before))
    landed_study = run_landed_study(root, vllm)
    now, beside = arm_of(answers, "now"), arm_of(answers, "vllm")
    refused = arm_of(answers, "refused")
    groups = {
        "fatal_guards": {
            "G1": freeze,
            "G2": locked_files_guard(),
            "G3": engine_guard(answers),
            "G4": baseline,
        },
        "families": {
            **scoring.what_the_engine_does(now),
            **scoring.what_the_layers_do(now),
            **scoring.what_sglang_counts(now),
            **scoring.what_the_witness_saw(now),
            **scoring.beside_vllm(now, beside),
            **scoring.what_vllm_does(beside),
            **scoring.what_stays(
                {arm: arm_of(answers, arm) for arm in scoring.OFF_PATH_ARMS}, landed_study
            ),
            **scoring.what_is_refused(
                {text: refused[str(index)] for index, text in enumerate(EXPECTED["refusals"])},
                ledger["ledger/now"],
            ),
            **scoring.what_it_costs(now),
        },
        "controls": {
            "C1": scoring.wrong_models(now),
            "C2": scoring.both_ledgers(ledger["ledger/before"], ledger["ledger/now"]),
        },
    }
    passed = {name: all(one["passed"] for one in group.values()) for name, group in groups.items()}
    if not passed["fatal_guards"]:
        status = "VOID"
    else:
        status = "PASS" if all(passed.values()) else "FAIL"
    return {
        "schema": SCHEMA,
        "study_id": EXPECTED["study_id"],
        "tasks": EXPECTED["tasks"],
        "calibration_claim": False,
        "status": status,
        "summary": {
            name: f"{sum(one['passed'] for one in group.values())}/{len(group)}"
            for name, group in groups.items()
        },
        **groups,
        "cells": scoring.table(now),
        "vllm_cells": scoring.table_of_vllm(beside),
        "provenance": {
            "python": platform.python_version(),
            "processor_seconds": scoring.processor_seconds(now),
            "share_of_the_step_sink": round(float(scoring.share_of_the_sink(now.values())), 4),
            "largest_share_in_a_cell": round(
                max(float(scoring.share_of_the_sink([answer])) for answer in now.values()), 4
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, required=True, help="a new folder outside")
    parser.add_argument("--sglang-python", required=True, help="has SGLang")
    parser.add_argument("--vllm-python", required=True, help="has vLLM 0.27.1")
    parser.add_argument("--check", action="store_true", help="compare with results.json")
    arguments = parser.parse_args()
    root = arguments.output_root.resolve()
    result = evaluate(root, arguments.sglang_python, arguments.vllm_python)
    # the same types that a file gives back
    result = json.loads(json.dumps(result, sort_keys=True))
    (root / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"status": result["status"], **result["summary"]}, indent=2))
    for line in failures(result):
        print("failed:", line)
    if result["status"] != "PASS":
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
