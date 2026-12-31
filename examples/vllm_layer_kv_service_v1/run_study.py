"""Run or check the study of VLLM-46 and VLLM-11.

    python run_study.py --output-root DIR --native-python PYTHON --vllm-python PYTHON [--check]

Both interpreters have vLLM 0.27.1. The one of ``--native-python`` is its CPU build, which
runs the model. The other one may be any build, since ``SimWorker`` takes the place of the
worker. No device and no network simulator is used. All runs together take a few minutes.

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
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

from study_io import EXPECTED, REPOSITORY, STUDY, verdict

if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from examples.vllm_adapter_completeness_v1.run_study import failures, git, git_text, lf_sha256

SCHEMA = "simllm-vllm-layer-kv-service-results-v1"
FREEZE_COMMIT = "3dbb9db4d43761591b430a99fc012a991cbebe28"
FREEZE_LF_SHA256 = {
    "expectations.json": "3203a8ef899eee7feb1f6e0f80e77fff13a098ac3477f1d9346e4ca8cd124aba",
    "expectations.md": "b28013e961caec824d1a9653361ab8b1ac8d6d3f5469fc6af67b5e11ca3fce57",
    "predict.py": "3ba3285213892ea277faff6c537653f406813750c8a24ce4d925d02a0d682f49",
}
CELLS = EXPECTED["cells"]
#: one engine takes up to three gigabytes and little more than one processor
ENGINES_AT_ONCE = 8
#: the files of a run that the old and the new packages have to agree on
STEP_FILES = ("steps.jsonl", "results.jsonl", "reports.txt")
OBSERVER_FILES = ("oracle.jsonl", "projection.json")
#: the cell on which the refusals and the changed steps are tried
SMALL = "same-step-prefix"
#: for each refusal of an engine what differs from a good job, the error, and its words
ENGINE_REFUSALS: dict[str, list[tuple[dict[str, Any], str, str]]] = {
    "the executor seam, which has no model runner": [
        ({"seam": "executor"}, "ValueError", "requires SimWorker")
    ],
    "an unknown value of the setting": [
        (
            {"environment": {"SIMLLM_VLLM_KV_SERVICE": "every-layer"}},
            "ValueError",
            "must be in-kernel or per-layer",
        )
    ],
    "no v3 observer in the process": [
        ({"observer": None}, "RuntimeError", "no KV observer is active"),
        ({"observer": "v2"}, "RuntimeError", "records level v2"),
    ],
    # vLLM turns asynchronous scheduling on by itself, but never on its CPU platform
    "asynchronous scheduling": [
        (
            {"platform": "cuda", "engine_options": {"async_scheduling": None}},
            "ValueError",
            "--no-async-scheduling",
        )
    ],
    "two tensor-parallel ranks": [
        (
            {
                "platform": "cuda",
                "seam": "worker",
                "engine_options": {
                    "tensor_parallel_size": 2, "distributed_executor_backend": "mp"
                },
            },
            "ValueError",
            "world_size=2",
        )
    ],
    "a pool that is not as large as the engine's": [
        (
            {"pool_blocks": CELLS[SMALL]["engine"]["num_blocks"]},
            "ValueError",
            "the engine's pool has",
        )
    ],
    "a layer whose reads take longer than its computation": [
        ({"rate_bps": CELLS[SMALL]["rate_bps"] // 1000}, "ValueError", "the KV reads of layer")
    ],
}
#: the refusals that need no engine, and their words
RUNTIME_REFUSALS = {
    "a lowerer without a KV rate gets KV observations": "need kv_service_rate_bps",
    "a lowerer with a KV rate gets a step without them": "every step needs its observed KV",
    "a KV rate that is not the memory rate of the runtime": "serves KV bytes at hbm_rate_bps",
    "a runtime whose pool is not declared by layers": "must declare num_layers",
    "a runtime that also charges launches": "without launch_service_ps",
}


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
    wanted = {
        "version": EXPECTED["engine_version"],
        "sources_sha256": EXPECTED["engine_sources_sha256"],
    }
    checks: dict[str, bool] = {}
    for name, answer in answers.items():
        build = "the CPU build" if name.startswith("native/") else "the build of the simulated runs"
        checks[build] = checks.get(build, True) and answer["engine"] == wanted
    return verdict(checks, version=EXPECTED["engine_version"])


def code_before(folder: Path) -> dict[str, Any]:
    """Unpack the packages of the baseline commit, and say whether they are the right ones."""

    commit = EXPECTED["baseline_commit"]
    with tarfile.open(fileobj=io.BytesIO(git("archive", commit, "simllm"))) as archive:
        archive.extractall(folder, filter="data")
    return verdict(
        {
            "before_the_freeze": is_ancestor(commit, FREEZE_COMMIT),
            "without_the_feature": not (folder / "simllm/backends/kv_service.py").exists(),
        },
        baseline_commit=commit,
    )


# The runs


def engine_jobs() -> dict[str, dict[str, Any]]:
    """Return what every run differs in, under the name of its folder."""

    jobs: dict[str, dict[str, Any]] = {}
    for name, cell in CELLS.items():
        if cell["native"]:
            jobs[f"native/{name}"] = {"arm": "native", "cell": name}
        details = [None, "v3"] + (["v1", "v2"] if name in EXPECTED["detail_cells"] else [])
        for code in ("before", "now"):
            for detail in details:
                jobs[f"{code}-{detail or 'off'}/{name}"] = {
                    "cell": name,
                    "code": code,
                    "observer": detail,
                    "kv_service": None,
                }
        jobs[f"layers/{name}"] = {"cell": name, "mutate": name == SMALL}
    for number, (_, _, changes) in enumerate(engine_refusals()):
        jobs[f"refusal/{number}"] = {"cell": SMALL, "expect_refusal": True, **changes}
    good = {"arm": "simulated", "code": "now", "observer": "v3", "kv_service": "per-layer"}
    return {name: good | job for name, job in jobs.items()}


def engine_refusals() -> list[tuple[str, tuple[str, str], dict[str, Any]]]:
    return [
        (text, (error, words), changes)
        for text, tries in ENGINE_REFUSALS.items()
        for changes, error, words in tries
    ]


def run_engines(root: Path, packages: dict[str, Path], pythons: dict[str, str]) -> dict[str, Any]:
    """Run every engine, a few at a time and the longest first, and return the answers."""

    jobs = engine_jobs()
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("SIMLLM_VLLM_", "VLLM_"))}

    def run(name: str) -> int:
        job, out = dict(jobs[name]), root / name
        cell = {k: v for k, v in CELLS[job["cell"]].items() if k != "predicted"}
        configs = EXPECTED["models"][cell["model"]]
        (out / "model").mkdir(parents=True)
        (out / "model/config.json").write_text(
            json.dumps(configs["native_config" if job["arm"] == "native" else "config"]),
            encoding="utf-8",
        )
        job |= {
            "cell": cell,
            "packages": str(packages[job["code"]]),
            "model": str(out / "model"),
            "out": str(out),
        }
        (out / "job.json").write_text(json.dumps(job), encoding="utf-8")
        with open(out / "log.txt", "wb") as log:
            return subprocess.run(
                [pythons[job["arm"]], str(STUDY / "engine_arm.py"), str(out / "job.json")],
                env=clean,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode

    names = sorted(jobs, key=lambda name: -CELLS[jobs[name]["cell"]]["predicted"]["accesses"])
    with ThreadPoolExecutor(ENGINES_AT_ONCE) as pool:
        returned = dict(zip(names, pool.map(run, names), strict=True))
    stop_if_failed({name: root / name / "log.txt" for name in names if returned[name]})
    return {
        name: json.loads((root / name / "answer.json").read_text(encoding="utf-8"))
        for name in jobs
    }


def run_runtime(root: Path, packages: dict[str, Path]) -> dict[str, Any]:
    """Run what needs no engine, one program after the other, so that nothing slows them."""

    few, many = (EXPECTED["speed"][name] for name in ("requests", "larger_requests"))
    programs = {
        "refusals": ("now", ["refusals"], []),
        "before": ("before", ["speed"], [few, 1]),
        "now": ("now", ["speed"], [few, 3]),
        "larger": ("now", ["speed"], [many, 3]),
    }
    answers = {}
    for name, (code, lane, numbers) in programs.items():
        out = root / "runtime" / name
        out.mkdir(parents=True)
        with open(out / "log.txt", "wb") as log:
            status = subprocess.run(
                [sys.executable, str(STUDY / "runtime_arm.py"), str(packages[code]), *lane]
                + [str(out), *map(str, numbers)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
        stop_if_failed({name: out / "log.txt"} if status else {})
        answers[name] = json.loads((out / "answer.json").read_text(encoding="utf-8"))
    return answers


def stop_if_failed(logs: dict[str, Path]) -> None:
    if logs:
        ends = "\n".join(
            f"{name}:\n{log.read_text(encoding='utf-8', errors='replace')[-2000:]}"
            for name, log in logs.items()
        )
        raise SystemExit(f"void: these programs did not finish: {', '.join(logs)}\n{ends}")


# What the runs say


class Runs:
    """The answers and the files of all runs."""

    def __init__(self, root: Path, answers: dict[str, Any]) -> None:
        self.root = root
        self.answers = answers

    def lines(self, name: str, file: str) -> list[dict[str, Any]]:
        text = (self.root / name / file).read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    def metrics(self, name: str) -> dict[str, dict[str, Any]]:
        """Return the last metrics of every request, which cover all of its tokens."""

        return {
            row["request_id"]: row
            for step in self.lines(name, "results.jsonl")
            for row in step["request_metrics"]
        }

    def same_files(self, one: str, other: str, files: tuple[str, ...]) -> bool:
        def content(name: str, file: str) -> bytes:
            return (self.root / name / file).read_bytes()

        return all(content(one, file) == content(other, file) != b"" for file in files)


def accesses(runs: Runs) -> dict[str, dict[str, Any]]:
    """The family I: who reads and writes what."""

    checks: dict[str, dict[str, bool]] = {name: {} for name in ("I1", "I2", "I3", "I4", "I5")}
    calls = operations = 0
    for name, cell in CELLS.items():
        predicted, answer = cell["predicted"], runs.answers[f"layers/{name}"]
        frozen = (predicted["steps"], predicted["accesses"], predicted["access_sha256"])
        if cell["native"]:
            native = runs.answers[f"native/{name}"]
            calls += native["calls"]
            checks["I1"][name] = (
                (native["steps"], native["accesses"], native["access_sha256"]) == frozen
                and native["steps_with_other_calls"] == 0
                and native["calls"] == 2 * cell["shape"]["layers"] * predicted["steps"]
            )
        checks["I2"][name] = (
            answer["steps"],
            answer["accesses"],
            answer["access_sha256"],
        ) == frozen and answer["wrong_operations"] == 0

        projection = json.loads(
            (runs.root / f"layers/{name}/projection.json").read_text(encoding="utf-8")
        )
        of_a_token, rest = divmod(
            projection["pool"]["block_bytes"], projection["pool"]["block_tokens"]
        )
        scheduled = [step["scheduled"] for step in runs.lines(f"layers/{name}", "steps.jsonl")]
        new = [sum(item["num_new_tokens"] for item in items) for items in scheduled]
        context = [sum(item["context_length"] for item in items) for items in scheduled]
        checks["I3"][name] = (
            rest == 0
            and answer["write_bytes"] == [count * of_a_token for count in new]
            and answer["read_bytes"] == [count * of_a_token for count in context]
            # the last step has no tokens; it only gives blocks back
            and answer["write_bytes"] == [*predicted["write_bytes"], 0]
            and answer["read_bytes"] == [*predicted["read_bytes"], 0]
        )

        lifecycle = answer["lifecycle"]
        operations += lifecycle["executed"]
        checks["I4"][name] = (
            lifecycle["same"]
            and 0 < lifecycle["executed"] == lifecycle["projected"] == lifecycle["distinct"]
        )

        at_the_end = [predicted["live_blocks_at_end"], predicted["reclaimable_blocks_at_end"]]
        checks["I5"][name] = (
            answer["ledger_blocks"]
            == answer["engine_blocks"]
            == [*predicted["pool_after_schedule"], at_the_end]
            and at_the_end[0] == 0
            and answer["blocks_in_another_state"] == 0
        )
    observed = {"I1": {"calls": calls}, "I4": {"operations": operations}}
    return {name: verdict(found, **observed.get(name, {})) for name, found in checks.items()}


def times(runs: Runs) -> dict[str, dict[str, Any]]:
    """The family T: how the steps and the metrics change."""

    checks: dict[str, dict[str, bool]] = {name: {} for name in ("T1", "T2", "T3")}
    for name, cell in CELLS.items():
        predicted = cell["predicted"]
        ours, today = f"layers/{name}", f"before-off/{name}"
        write_ps, read_ps = ([*predicted[key], 0] for key in ("write_ps", "read_ps"))
        checks["T1"][name] = [
            longer["step_latency_ps"] - step["step_latency_ps"]
            for longer, step in zip(
                runs.lines(ours, "results.jsonl"), runs.lines(today, "results.jsonl"), strict=True
            )
        ] == write_ps
        checks["T2"][name] = runs.answers[ours]["attribution"] == [
            step | {"kv_ps": read + write, "kernel_ps": step["kernel_ps"] - read}
            for step, read, write in zip(
                runs.answers[today]["attribution"], read_ps, write_ps, strict=True
            )
        ] and all(step["kv_ps"] == 0 for step in runs.answers[today]["attribution"])
        new, old = runs.metrics(ours), runs.metrics(today)
        added = {
            request: str(Fraction(**new[request]["tpot_ps"]) - Fraction(**old[request]["tpot_ps"]))
            for request in new
            if new[request]["tpot_ps"] is not None
        }
        checks["T3"][name] = (
            new.keys() == old.keys()
            and {request: new[request]["ttft_ps"] - old[request]["ttft_ps"] for request in new}
            == predicted["ttft_added_ps"]
            and added == predicted["tpot_added_ps"]
        )
    return {name: verdict(found) for name, found in checks.items()}


def what_stays(runs: Runs) -> dict[str, dict[str, Any]]:
    """The family B: the same bytes from the old packages and the new ones."""

    return {
        "B1": verdict(
            {
                name: runs.same_files(f"before-off/{name}", f"now-off/{name}", STEP_FILES)
                for name in CELLS
            }
        ),
        "B2": verdict(
            {
                name: runs.same_files(
                    f"before-v3/{name}", f"now-v3/{name}", STEP_FILES + OBSERVER_FILES
                )
                for name in CELLS
            }
        ),
        "B3": verdict(
            {
                f"{name} {detail}": runs.same_files(
                    f"before-{detail}/{name}", f"now-{detail}/{name}", STEP_FILES + OBSERVER_FILES
                )
                for name in EXPECTED["detail_cells"]
                for detail in ("v1", "v2")
            }
        ),
    }


def refusals(runs: Runs, runtime: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The family R: what is refused, and in which words."""

    checks = dict.fromkeys(EXPECTED["refusals"], True)
    messages: dict[str, list[str]] = {text: [] for text in checks}
    tries = [
        (text, error, words, runs.answers[f"refusal/{number}"])
        for number, (text, (error, words), _) in enumerate(engine_refusals())
    ] + [
        (text, "ValueError", words, runtime["refusals"][text])
        for text, words in RUNTIME_REFUSALS.items()
    ]
    for text, error, words, answer in tries:
        messages[text].append(answer["message"])
        checks[text] = (
            checks[text]
            and answer["refused"] == error
            and words in answer["message"]
            and answer["steps_before"] == 0
        )
    changed = runs.answers[f"layers/{SMALL}"]["mutations"]
    return {
        "R1": verdict(
            {text: passed and bool(messages[text]) for text, passed in checks.items()},
            messages=messages,
        ),
        "R2": verdict(
            {
                text: changed[text]["message"] is not None and changed[text]["ledger_unchanged"]
                for text in EXPECTED["mutations"]
            },
            messages={text: changed[text]["message"] for text in EXPECTED["mutations"]},
        ),
    }


def speed(runtime: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The family P: how long the runtime itself needs."""

    frozen = EXPECTED["speed"]
    before, now, larger = (runtime[name] for name in ("before", "now", "larger"))
    return {
        "P1": verdict(
            {
                "the same step": before["operations"] == now["operations"] == frozen["operations"],
                "the same result": before["result_sha256"] == now["result_sha256"],
                "at least so many times faster": before["seconds"]
                >= frozen["at_least_times_faster"] * now["seconds"],
            }
        ),
        "P2": verdict(
            {
                "a larger step": larger["operations"] == frozen["larger_operations"],
                "at most so many times longer": larger["seconds"]
                <= frozen["at_most_times_longer"] * now["seconds"],
            }
        ),
    }


def controls(runs: Runs) -> dict[str, dict[str, Any]]:
    rates = [f"7b-batch-8-{gpu}" for gpu in ("a100", "h100", "b100")]
    answers = [runs.answers[f"layers/{name}"] for name in rates]
    same = ("access_sha256", "schedule_sha256", "write_bytes", "read_bytes", "ledger_blocks")
    latencies = [
        [step["step_latency_ps"] for step in runs.lines(f"layers/{name}", "results.jsonl")[:-1]]
        for name in rates
    ]
    with_steps = {
        name: job["cell"] for name, job in engine_jobs().items() if not name.startswith("refusal/")
    }
    return {
        "C1": verdict(
            {
                "the same accesses": all(
                    answer[key] == answers[0][key] for answer in answers for key in same
                ),
                "other times": all(len(set(steps)) == 3 for steps in zip(*latencies, strict=True)),
            }
        ),
        "C2": verdict(
            {
                cell: all(
                    runs.answers[name]["schedule_sha256"]
                    == CELLS[cell]["predicted"]["schedule_sha256"]
                    for name, of_it in with_steps.items()
                    if of_it == cell
                )
                for cell in CELLS
            },
            runs=len(with_steps),
        ),
    }


def table(runs: Runs) -> dict[str, dict[str, Any]]:
    """Return a few measured numbers of every cell, for people who read the results."""

    rows = {}
    for name in CELLS:
        answer = runs.answers[f"layers/{name}"]
        latencies, today = (
            [step["step_latency_ps"] for step in runs.lines(f"{arm}/{name}", "results.jsonl")]
            for arm in ("layers", "before-off")
        )
        kv = [step["kv_ps"] for step in answer["attribution"]]
        shares = [Fraction(part, whole) for part, whole in zip(kv, latencies, strict=True) if whole]
        new, old = (runs.metrics(f"{arm}/{name}") for arm in ("layers", "before-off"))
        rows[name] = {
            "steps": answer["steps"],
            "accesses": answer["accesses"],
            "pool_operations": answer["lifecycle"]["executed"],
            "bytes_written": sum(answer["write_bytes"]),
            "bytes_read": sum(answer["read_bytes"]),
            "time_before_ps": sum(today),
            "time_now_ps": sum(latencies),
            "time_of_kv_ps": sum(kv),
            "largest_share_of_kv_in_a_step": round(float(max(shares)), 4),
            "largest_ttft_added_ps": max(new[key]["ttft_ps"] - old[key]["ttft_ps"] for key in new),
            "largest_ttft_before_ps": max(row["ttft_ps"] for row in old.values()),
        }
    return rows


# The whole study


def evaluate(root: Path, pythons: dict[str, str]) -> dict[str, Any]:
    root.mkdir(parents=True)
    freeze = freeze_guard()
    baseline = code_before(root / "code-before")
    packages = {"before": root / "code-before", "now": REPOSITORY}
    runtime = run_runtime(root, packages)
    runs = Runs(root, run_engines(root, packages, pythons))
    groups = {
        "fatal_guards": {
            "G1": freeze,
            "G2": locked_files_guard(),
            "G3": engine_guard(runs.answers),
            "G4": baseline,
        },
        "families": {
            **accesses(runs),
            **times(runs),
            **what_stays(runs),
            **refusals(runs, runtime),
            **speed(runtime),
        },
        "controls": controls(runs),
    }
    summary = {
        name: f"{sum(one['passed'] for one in group.values())}/{len(group)}"
        for name, group in groups.items()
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
        "summary": summary,
        **groups,
        "cells": table(runs),
        "provenance": {
            "python": platform.python_version(),
            "seconds_of_the_runtime": {
                name: runtime[name]["seconds"] for name in ("before", "now", "larger")
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, required=True, help="a new folder outside")
    parser.add_argument("--native-python", required=True, help="has the CPU build of vLLM")
    parser.add_argument("--vllm-python", required=True, help="has any build of vLLM")
    parser.add_argument("--check", action="store_true", help="compare with results.json")
    arguments = parser.parse_args()
    pythons = {"native": arguments.native_python, "simulated": arguments.vllm_python}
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
