"""Run or check the study of the KV cache of a live vLLM engine (CORE-3).

    python run_study.py --output-root DIR --vllm-python PYTHON [--check]

PYTHON has vLLM 0.27.1. Any build will do, since ``SimWorker`` takes the place of the worker.
No device and no network simulator is used. The 61 engines take a few minutes, eight at once.

``--check`` runs everything again and compares with the tracked ``results.json``, except for
``provenance``, which has what belongs to the machine.
"""

from __future__ import annotations

import argparse
import hashlib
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

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

import predict
import refusals

from examples.vllm_adapter_completeness_v1.run_study import (
    failures,
    git,
    git_text,
    lf_sha256,
    verdict,
)

SCHEMA = "simllm-vllm-kv-lifecycle-cases-results-v1"
FREEZE_COMMIT = "cab0bd9886a7ff5d75d787ead873a7554aeb24e8"
FREEZE_LF_SHA256 = {
    "expectations.json": "cbfee9c0f9cf12501a69074b8dc8e2e8f6f23a49e6032dec50a56b7347d1fb8e",
    "expectations.md": "9d5ebc0ba75b12211cbc4badcf56a03ee504797645c85b8b323e0f43ad2717df",
    "predict.py": "e36bdc9396b8def31a7deece0d321f55f8b9a48fe8cebfc7822f4acaed99f8b1",
}
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
CELLS = EXPECTED["cells"]
#: one engine takes about a gigabyte and one processor
ENGINES_AT_ONCE = 8
#: what the frozen digests of single requests have, after the name
OF_A_REQUEST = (
    "ttft_ps",
    "tpot_ps",
    "longest_gap_ps",
    "preemptions",
    "lost_tokens",
    "refused_wait_ps",
    "preempted_wait_ps",
    "recompute_ps",
)
#: what vLLM measures too
OF_VLLM = {
    "eviction_lifetime_ps",
    "eviction_idle_ps",
    "ttft_ps",
    "tpot_ps",
    "inter_token_ps",
    "evicted_blocks",
    "preemptions",
}
#: words that the message of each refusal has to contain
REFUSAL_WORDS = {
    "statistics for a step sink without a KV pool": "only a sink with kv_service_rate_bps has",
    "statistics of another pool than that of the step sink": "but the step sink serves",
    "a request that arrives twice": "arrives twice",
    "a request that arrives after its first step": "after its first step",
    "a step that starts before the last one ended": "before the last one ended",
    "operations that lead to another pool than the runtime's": "lead to another pool than",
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
    identities = [answer["identity"] for answer in answers.values()]
    return verdict(
        {
            "version": {one["version"] for one in identities} == {EXPECTED["engine_version"]},
            "sources": all(
                one["sources_sha256"] == EXPECTED["engine_sources_sha256"] for one in identities
            ),
        },
        version=EXPECTED["engine_version"],
        engines=len(identities),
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
            "without_the_feature": not (folder / "simllm/core/kv_statistics.py").exists(),
        },
        baseline_commit=commit,
    )


# The runs


def engine_jobs() -> dict[str, dict[str, Any]]:
    """Return what every run differs in, under the name of its folder."""

    jobs = {
        f"now/{name}": {
            "cell": name,
            "code": "now",
            "statistics": True,
            "mutate": name == EXPECTED["mutation_cell"],
        }
        for name in CELLS
    }
    for arm, code in (("before", "before"), ("without", "now")):
        for name in EXPECTED["unchanged_cells"]:
            jobs[f"{arm}/{name}"] = {"cell": name, "code": code, "statistics": False}
    return jobs


def run_engines(root: Path, packages: dict[str, Path], python: str) -> dict[str, Any]:
    """Run every engine, a few at a time and the longest first, and return the answers."""

    jobs = engine_jobs()
    clean = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("SIMLLM", "VLLM", "PYTHON"))
    }

    def run(name: str) -> int:
        job, out = jobs[name], root / name
        # the engine's program does not get to see what the study expects of it
        cell = {key: value for key, value in CELLS[job["cell"]].items() if key != "predicted"}
        config = EXPECTED["models"][cell["model"]]
        (out / "model").mkdir(parents=True)
        (out / "model/config.json").write_text(json.dumps(config), encoding="utf-8")
        job = job | {
            "cell": cell,
            "model": str(out / "model"),
            "model_config": config,
            "kv_rate_bps": EXPECTED["gpus"][cell["gpu"]]["kv_rate_bps"],
            "gaps": EXPECTED["gaps"],
            "packages": str(packages[job["code"]]),
            "engine_sources": list(EXPECTED["engine_sources_sha256"]),
            "out": str(out),
        }
        (out / "job.json").write_text(json.dumps(job), encoding="utf-8")
        with open(out / "log.txt", "wb") as log:
            return subprocess.run(
                [python, str(STUDY / "engine_arm.py"), str(out / "job.json")],
                cwd=out,
                env=clean,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode

    names = sorted(jobs, key=lambda name: -CELLS[jobs[name]["cell"]]["predicted"]["steps"])
    with ThreadPoolExecutor(ENGINES_AT_ONCE) as pool:
        returned = dict(zip(names, pool.map(run, names), strict=True))
    stop_if_failed({name: root / name / "log.txt" for name in names if returned[name]})
    return {
        name: json.loads((root / name / "answer.json").read_text(encoding="utf-8"))
        for name in jobs
    }


def run_landed_study(root: Path) -> str:
    """Run the first study of CORE-3 with today's packages. Return the digest of its results."""

    log = root / "landed.log"
    environment = os.environ | {"PYTHONPATH": str(REPOSITORY), "PYTHONDONTWRITEBYTECODE": "1"}
    with open(log, "wb") as stream:
        status = subprocess.run(
            [sys.executable, str(REPOSITORY / EXPECTED["landed_study"]["program"])]
            + ["--out", str(root / "landed")],
            cwd=root,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
    stop_if_failed({"landed": log} if status else {})
    return lf_sha256((root / "landed/results.json").read_bytes())


def stop_if_failed(logs: dict[str, Path]) -> None:
    if logs:
        ends = "\n".join(
            f"{name}:\n{log.read_text(encoding='utf-8', errors='replace')[-2000:]}"
            for name, log in logs.items()
        )
        raise SystemExit(f"void: these programs did not finish: {', '.join(logs)}\n{ends}")


# What the runs say


def of_every_cell(answers: dict[str, Any]) -> dict[str, Any]:
    """Return the runs with today's packages and with statistics."""

    return {name: answers[f"now/{name}"] for name in CELLS}


def summary_of(statistics: dict[str, Any]) -> dict[str, Any]:
    """Return the statistics of a pool without the rows of single requests."""

    return {
        name: value
        for name, value in statistics.items()
        if name not in ("schema", "pool_id", "requests")
    }


def requests_digest(cell: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """Hash the rows of single requests in the order of the workload."""

    by_name = {row["request_id"]: row for row in rows}
    names = [item["name"] for item in predict.expand(cell["workload"], EXPECTED["gaps"])]
    if len(rows) != len(by_name) or by_name.keys() != set(names):
        return "rows of other requests"
    return predict.digest(
        (name, *(by_name[name][column] for column in OF_A_REQUEST)) for name in names
    )


def bytes_of_a_token(model: dict[str, Any]) -> int:
    """Return what all layers keep of one token: keys and values of two bytes an element."""

    heads = model["num_attention_heads"]
    head_size = model.get("head_dim") or model["hidden_size"] // heads
    return 2 * 2 * model["num_key_value_heads"] * head_size * model["num_hidden_layers"]


def per_cell(now: dict[str, Any], holds: Any, **observed: Any) -> dict[str, Any]:
    """Return a verdict with one check for every cell: ``holds(answer, predicted)``."""

    return verdict(
        {name: holds(now[name], cell["predicted"]) for name, cell in CELLS.items()}, **observed
    )


def the_engine(now: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The families S and V: what the engine does, and what it measures itself."""

    def equal(*names: str) -> Any:
        return lambda answer, predicted: all(answer[name] == predicted[name] for name in names)

    def equal_in_the_engine(*names: str) -> Any:
        return lambda answer, predicted: all(
            answer["engine"][name] == predicted["engine"][name] for name in names
        )

    def measures_the_same(answer: dict[str, Any], _: dict[str, Any]) -> bool:
        measured, told = answer["engine"]["measured"], answer["statistics"]
        return measured.keys() == OF_VLLM and all(told[name] == measured[name] for name in measured)

    admissions = equal_in_the_engine("admitted", "admitted_after_preemption")

    def finds_the_same(answer: dict[str, Any], predicted: dict[str, Any]) -> bool:
        engine = answer["engine"]
        hits = engine["admitted"][2] + engine["admitted_after_preemption"][2]
        return admissions(answer, predicted) and hits == answer["statistics"]["found_tokens"]

    return {
        "S1": per_cell(now, equal("steps", "schedule_sha256")),
        "S2": per_cell(now, equal("times_sha256")),
        "S3": per_cell(now, equal("pool_sha256")),
        "V1": per_cell(now, measures_the_same),
        "V2": per_cell(
            now,
            equal_in_the_engine(
                "eviction_events", "events_of_blocks_never_cached", "eviction_events_sha256"
            ),
            events=sum(answer["engine"]["eviction_events"] for answer in now.values()),
        ),
        "V3": per_cell(now, finds_the_same),
        "V4": per_cell(now, equal_in_the_engine("used_blocks_sha256")),
    }


def the_statistics(now: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The family M."""

    def adds_up(answer: dict[str, Any], predicted: dict[str, Any]) -> bool:
        told = answer["statistics"]
        tokens = told["written_tokens"] + told["found_tokens"] - told["lost_tokens"]
        return tokens == predicted["tokens_at_the_end"]

    other_values = {}
    for name, cell in CELLS.items():
        told, predicted = summary_of(now[name]["statistics"]), cell["predicted"]["statistics"]
        other = {key: told.get(key) for key in predicted if told.get(key) != predicted[key]}
        if other:
            other_values[name] = other
    return {
        "M1": per_cell(
            now,
            lambda answer, predicted: summary_of(answer["statistics"]) == predicted["statistics"],
            other_values=other_values,
        ),
        "M2": verdict(
            {
                name: requests_digest(cell, now[name]["statistics"]["requests"])
                == cell["predicted"]["requests_sha256"]
                for name, cell in CELLS.items()
            },
            requests=sum(len(answer["statistics"]["requests"]) for answer in now.values()),
        ),
        "M3": per_cell(now, adds_up),
    }


def lost_tokens(now: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The family R: what becomes of the tokens that a preemption takes."""

    in_bytes = {}
    for name, cell in CELLS.items():
        steps = now[name]["in_the_steps"]
        of_a_token = bytes_of_a_token(EXPECTED["models"][cell["model"]])
        in_bytes[name] = (
            now[name]["rewritten_bytes_sha256"] == cell["predicted"]["rewritten_bytes_sha256"]
            and steps["rewritten_bytes"] == steps["rewritten_tokens"] * of_a_token
        )

    def all_come_back(answer: dict[str, Any], _: dict[str, Any]) -> bool:
        ledger, told = answer["in_the_ledger"], answer["statistics"]
        back = ("rewritten_tokens", "refound_tokens", "missing_tokens")
        return (
            ledger["recomputed_tokens"] == told["lost_tokens"] == sum(told[key] for key in back)
            and all(ledger[key] == told[key] for key in back)
            and ledger["missing_tokens"] == 0
            and ledger["rewritten_tokens"] == answer["in_the_steps"]["rewritten_tokens"]
            and ledger["rewritten_bytes"] == answer["in_the_steps"]["rewritten_bytes"]
        )

    def costs_nothing_itself(answer: dict[str, Any], predicted: dict[str, Any]) -> bool:
        return answer["recomputes"] == {
            "operations": predicted["statistics"]["preemptions"], "bytes": 0, "duration_ps": 0
        }

    return {
        "R1": per_cell(
            now,
            lambda answer, predicted: answer["rewritten_sha256"] == predicted["rewritten_sha256"],
        ),
        "R2": verdict(in_bytes),
        "R3": per_cell(
            now,
            all_come_back,
            tokens={
                name: sum(answer["statistics"][f"{name}_tokens"] for answer in now.values())
                for name in ("lost", "rewritten", "refound")
            },
        ),
        "R4": per_cell(
            now,
            costs_nothing_itself,
            recomputes=sum(answer["recomputes"]["operations"] for answer in now.values()),
        ),
    }


def what_stays(answers: dict[str, Any], landed_sha256: str) -> dict[str, dict[str, Any]]:
    """The family U: the same bytes with and without the feature."""

    nothing = hashlib.sha256(b"").hexdigest()
    checks = {}
    for name in EXPECTED["unchanged_cells"]:
        before, without, now = (answers[f"{arm}/{name}"] for arm in ("before", "without", "now"))
        printed = now["printed_sha256"]
        checks[name] = (
            before["printed_sha256"] == without["printed_sha256"] == printed
            and printed.keys() == {"kv", "records", "results", "runtime"}
            and nothing not in printed.values()
            and "statistics" in now
            and "statistics" not in before.keys() | without.keys()
        )
    return {
        "U1": verdict(checks),
        "U2": verdict(
            {
                "kv_cache_strategies writes its published file": landed_sha256
                == EXPECTED["landed_study"]["results_lf_sha256"]
            }
        ),
    }


def what_is_refused(now: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The family X."""

    messages = refusals.messages()
    not_tried = {"message": None, "ledger_unchanged": False}
    tried = now[EXPECTED["mutation_cell"]]["mutations"]
    changed = {text: tried.get(text, not_tried) for text in EXPECTED["mutations"]}
    # the ledger takes the step as it was
    accepted = "nothing" in tried and tried["nothing"]["message"] is None
    return {
        "X1": verdict(
            {
                text: bool(messages[text])
                and all(one is not None and REFUSAL_WORDS[text] in one for one in messages[text])
                for text in EXPECTED["refusals"]
            },
            messages=messages,
        ),
        "X2": verdict(
            {
                text: accepted
                and one["message"] is not None
                and one["ledger_unchanged"]
                for text, one in changed.items()
            },
            messages={text: one["message"] for text, one in changed.items()},
        ),
    }


def processor_seconds(now: dict[str, Any]) -> dict[str, float]:
    parts = ("engine", "sink", "statistics", "study")
    return {
        part: round(sum(answer["processor_ns"][part] for answer in now.values()) / 1e9, 1)
        for part in parts
    }


def share_of_the_sink(answers: list[dict[str, Any]]) -> Fraction:
    """Return the statistics' processor time in units of the rest of the step sink's."""

    spent = [answer["processor_ns"] for answer in answers]
    return Fraction(sum(one["statistics"] for one in spent), sum(one["sink"] for one in spent))


def families(answers: dict[str, Any], landed_sha256: str) -> dict[str, dict[str, Any]]:
    now = of_every_cell(answers)
    share = share_of_the_sink(list(now.values()))
    return {
        **the_engine(now),
        **the_statistics(now),
        **lost_tokens(now),
        **what_stays(answers, landed_sha256),
        **what_is_refused(now),
        "P1": verdict(
            {
                "at most a tenth of the step sink": share
                <= Fraction(EXPECTED["at_most_share_of_the_step_sink"])
            }
        ),
    }


def controls(now: dict[str, Any]) -> dict[str, dict[str, Any]]:
    noticed = EXPECTED["cells_that_notice"]
    seen, blind = (
        {name: summary_of(answer[key]) for name, answer in now.items()}
        for key in ("statistics", "blind_statistics")
    )
    digests = {name: predict.digest_of(told) for name, told in blind.items()}
    return {
        "C1": verdict(
            {
                name: seen[name]
                != predict.summary(predict.play(CELLS[name], EXPECTED, newest_first=True))
                for name in noticed["newest_first"]
            }
        ),
        "C2": verdict(
            {
                name: digests[name] == cell["predicted"]["statistics_with_late_releases_sha256"]
                and (blind[name] != seen[name]) == (name in noticed["late_releases"])
                for name, cell in CELLS.items()
            },
            cells_that_differ=[name for name in CELLS if blind[name] != seen[name]],
        ),
    }


def table(now: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return a few measured numbers of every cell, for people who read the results."""

    def share(part: int, whole: int) -> float:
        return round(part / whole, 4)

    def of(tail: dict[str, Any] | None, key: str) -> Any:
        return None if tail is None else tail[key]

    rows = {}
    for name, answer in now.items():
        cell, told = CELLS[name], answer["statistics"]
        span_ps = told["ended_at_ps"] - told["started_at_ps"]
        empty, pool_ps = told["fragmentation"], span_ps * (cell["engine"]["num_blocks"] - 1)
        rows[name] = {
            "steps": answer["steps"],
            "time_ps": span_ps,
            "share_of_prompts_found": share(
                answer["engine"]["admitted"][2], cell["predicted"]["prompt_tokens"]
            ),
            "share_of_the_pool_in_use": share(told["live_block_ps"], pool_ps),
            "share_of_the_pool_cached": share(told["cached_block_ps"], pool_ps),
            "share_of_empty_slots": share(empty["numerator"], empty["denominator"]),
            "evicted_blocks": told["evicted_blocks"],
            "eviction_age_p50_ps": of(told["eviction_age_ps"], "p50"),
            "eviction_age_max_ps": of(told["eviction_age_ps"], "max"),
            "preemptions": told["preemptions"],
            "lost_tokens": told["lost_tokens"],
            "rewritten_tokens": told["rewritten_tokens"],
            "refound_tokens": told["refound_tokens"],
            "requests_that_waited": of(told["capacity_wait_ps"], "count") or 0,
            "longest_wait_ps": of(told["capacity_wait_ps"], "max"),
            "share_of_time_with_a_wait": share(told["blocked_ps"], span_ps),
            "ttft_p50_ps": told["ttft_ps"]["p50"],
            "ttft_p99_ps": told["ttft_ps"]["p99"],
            "inter_token_p50_ps": told["inter_token_ps"]["p50"],
            "longest_gap_ps": told["inter_token_ps"]["max"],
        }
    return rows


# The whole study


def evaluate(root: Path, python: str) -> dict[str, Any]:
    root.mkdir(parents=True)
    freeze = freeze_guard()
    baseline = code_before(root / "code-before")
    landed_sha256 = run_landed_study(root)
    packages = {"before": root / "code-before", "now": REPOSITORY}
    answers = run_engines(root, packages, python)
    now = of_every_cell(answers)
    groups = {
        "fatal_guards": {
            "G1": freeze,
            "G2": locked_files_guard(),
            "G3": engine_guard(answers),
            "G4": baseline,
        },
        "families": families(answers, landed_sha256),
        "controls": controls(now),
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
        "cells": table(now),
        "provenance": {
            "python": platform.python_version(),
            "processor_seconds": processor_seconds(now),
            "share_of_the_step_sink": round(float(share_of_the_sink(list(now.values()))), 4),
            "largest_share_in_a_cell": round(
                max(float(share_of_the_sink([answer])) for answer in now.values()), 4
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, required=True, help="a new folder outside")
    parser.add_argument("--vllm-python", required=True, help="has vLLM 0.27.1")
    parser.add_argument("--check", action="store_true", help="compare with results.json")
    arguments = parser.parse_args()
    # the same types that a file gives back
    result = json.loads(
        json.dumps(
            evaluate(arguments.output_root.resolve(), arguments.vllm_python), sort_keys=True
        )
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
