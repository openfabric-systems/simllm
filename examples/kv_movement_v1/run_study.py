"""Run or check the study of moving a KV cache (CORE-3).

    python run_study.py --output-root DIR [--check]

It needs this repository with its history and nothing else: no engine, no device and no
network simulator. A run takes less than a minute.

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
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from examples.vllm_adapter_completeness_v1.run_study import (
    failures,
    git,
    git_text,
    lf_sha256,
    verdict,
)

SCHEMA = "simllm-kv-movement-results-v1"
FREEZE_COMMIT = "0d421e508ec37ccdfd6c7d2c2808c03dc9f029f8"
FREEZE_LF_SHA256 = {
    "expectations.json": "f9e54396e1ab54cde81f60499a7aae87aaabef5493584e725ba7f0dc77de6b5c",
    "expectations.md": "c3999bb8b0932233e42d6f83c766cbb596af64d3806cb3acbc01a85816707f3f",
    "predict.py": "8ae0ec3242126330d6e177d0fa472971d0a60a41871f8d400d88f936cc69a375",
}
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
PREDICTED = EXPECTED["predicted"]
MOVEMENTS = ("to-host", "from-host", "to-gpu-in-node", "to-gpu-in-other-node")
#: words of which the message of each refusal has to contain one
REFUSAL_WORDS: dict[str, str | tuple[str, ...]] = {
    "a swap without a KV pool": "SWAP requires a declared KV pool",
    "a transfer without a KV pool": "TRANSFER requires a declared KV pool",
    "a transfer that does not say where to": "requires a cause naming where its bytes go",
    "a swap without a copy engine for its direction": "no copy engine supporting device_to_host",
    "a swap to a place that no copy engine reaches": "'disk' must identify host or",
    "a swap to another GPU": "a swap moves blocks between its own GPU and host memory",
    "a transfer from host memory to host memory": "goes from host memory to host memory",
    "a transfer from host memory to another GPU of the node": "of the same node",
    "a read of blocks that are in host memory": ("blocks in host memory", "which is in 'host'"),
    "a layer writes into blocks that are in host memory": "which is in 'host'",
    "one transfer of blocks that are in two places": "different tiers (device, host)",
    "a swap that moves less than its blocks hold": "what stays behind would be lost",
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


def unpack(commit: str, folder: Path, *paths: str) -> None:
    folder.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(git("archive", commit, *paths))) as archive:
        archive.extractall(folder, filter="data")


def code_before(folder: Path) -> dict[str, Any]:
    """Unpack the packages of the baseline commit, and say whether they are the right ones."""

    commit = EXPECTED["baseline_commit"]
    unpack(commit, folder, "simllm")
    runtime = (folder / "simllm/core/runtime.py").read_text(encoding="utf-8")
    return verdict(
        {
            "before_the_freeze": is_ancestor(commit, FREEZE_COMMIT),
            "without_the_feature": "def _kv_movement(" not in runtime,
        },
        baseline_commit=commit,
    )


# The runs


def run_programs(root: Path) -> dict[str, Any]:
    """Run the four programs side by side and return what they wrote."""

    landed = EXPECTED["landed_study"]
    program = Path(landed["program"])
    unpack(landed["commit"], root / "code-landed", "simllm", program.parent.as_posix())
    commands = {
        "now": [STUDY / "movement_arm.py", REPOSITORY, root / "now", "now"],
        "before": [STUDY / "movement_arm.py", root / "code-before", root / "before", "before"],
        "landed-now": [REPOSITORY / program, "--out", root / "landed-now"],
        "landed-then": [root / "code-landed" / program, "--out", root / "landed-then"],
    }
    packages = {"landed-now": REPOSITORY, "landed-then": root / "code-landed"}

    def run(name: str) -> int:
        environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        if name in packages:
            environment["PYTHONPATH"] = str(packages[name])
        with open(root / f"{name}.log", "wb") as log:
            return subprocess.run(
                [sys.executable, *map(str, commands[name])],
                cwd=root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode

    with ThreadPoolExecutor(len(commands)) as pool:
        returned = dict(zip(commands, pool.map(run, commands), strict=True))
    for name, code in returned.items():
        if code:
            end = (root / f"{name}.log").read_text(encoding="utf-8", errors="replace")[-2000:]
            raise SystemExit(f"void: {name} did not finish\n{end}")
    return {
        name: json.loads((root / name / "answer.json").read_text(encoding="utf-8"))
        for name in ("now", "before")
    } | {
        name: lf_sha256((root / name / "results.json").read_bytes()) for name in packages
    }


# What the runs say


def says(message: str | None, refusal: str) -> bool:
    words = REFUSAL_WORDS[refusal]
    return message is not None and any(
        one in message for one in ((words,) if isinstance(words, str) else words)
    )


def durations(rows: dict[str, list[int]]) -> dict[str, int]:
    return {name: rows[name][1] - rows[name][0] for name in MOVEMENTS}


def restore_checks(now: dict[str, Any]) -> dict[str, bool]:
    checks = {}
    for name, cell in EXPECTED["inputs"]["restore"].items():
        predicted, today, found = PREDICTED["restore"][name], cell["today"], now["restore"][name]
        first = {arm: answer["ttft_ps"] for arm, answer in found.items()}
        checks |= {
            f"{name}: kept and computed again as before": first["kept"] == today["kept_ttft_ps"]
            and first["again"] == today["computed_again_ttft_ps"],
            f"{name}: the swap out": found["swapped"]["step_before_ps"]
            == predicted["swap_out_step_ps"],
            f"{name}: the first token": first["swapped"] == predicted["swapped_in_ttft_ps"],
            f"{name}: the next token": {answer["tpot_ps"] for answer in found.values()}
            == {str(today["tpot_ps"])},
            f"{name}: the slower link loses": first["slower_link"]
            == predicted["slower_link"]["ttft_ps"]
            > first["again"],
            f"{name}: the faster link wins": first["faster_link"]
            == predicted["faster_link"]["ttft_ps"]
            < first["again"],
        }
    return checks


def families(root: Path, answers: dict[str, Any]) -> dict[str, dict[str, Any]]:
    now = answers["now"]
    moved, twins = now["bytes"], now["same_service"]
    tries = {text: now["refusals"].get(text, []) for text in EXPECTED["refusals"]}
    steps = sum(answer["steps"] for cell in now["restore"].values() for answer in cell.values())
    landed = EXPECTED["landed_study"]["results_lf_sha256"]
    return {
        "M1": verdict(
            {
                name: now["movements"][name] == cell["started_finished_completed_ps"]
                for name, cell in PREDICTED["movements"].items()
            }
        ),
        "M2": verdict(
            {
                # without a delivery delay an operation is complete when it leaves its resources
                name: now["sharing"][name] == {key: [*row, row[1]] for key, row in cell.items()}
                for name, cell in PREDICTED["sharing"].items()
            }
        ),
        "M3": verdict(
            {
                name: now["handoff"][name]
                == cell
                | {
                    "tpot_ps": str(cell["tpot_ps"]),
                    "ttft_after_the_first_step_ps": cell["ttft_ps"],
                }
                for name, cell in PREDICTED["handoff"].items()
            }
        ),
        "M4": verdict(restore_checks(now)),
        "M5": verdict(
            {
                cell["after"]: found == cell
                for found, cell in zip(now["offload"], PREDICTED["offload"], strict=True)
            }
        ),
        "M6": verdict(
            {
                "one link carries all bytes, and the completion event has them": moved["wrong"]
                == []
                and moved["movements"] > 0,
                "the ledger counts the same bytes": moved["as_in_the_ledger"],
            },
            movements=moved["movements"],
            bytes=moved["bytes"],
        ),
        "M7": verdict(
            {f"copy: {name}": same for name, same in twins["copies"].items()}
            | {f"send: {name}": same for name, same in twins["sends"].items()}
        ),
        "M8": verdict(
            {
                text: bool(found)
                and all(one["state_unchanged"] and says(one["message"], text) for one in found)
                for text, found in tries.items()
            },
            messages={text: [one["message"] for one in found] for text, found in tries.items()},
        ),
        "M9": verdict(
            {
                "the graph of the known defect": now["known_defect"] == {"0": None, "7": None},
                "every step of the handoff and of the second turn": len(now["handoff"]) == 2
                and steps == 25 * len(PREDICTED["restore"]),
            }
            | {
                text: all(found[text]["reducer"] for found in now["forgeries"].values())
                for text in EXPECTED["forgeries"]
            },
            messages=now["forgeries"]["7"],
        ),
        "M10": verdict(
            {
                group: (root / "now" / f"{group}.txt").read_bytes()
                == (root / "before" / f"{group}.txt").read_bytes()
                != b""
                for group in EXPECTED["unchanged"]
            }
            | {
                "kv_cache_strategies writes its published file": answers["landed-now"] == landed,
                "and so does the code of its own commit": answers["landed-then"] == landed,
            }
        ),
    }


def controls(answers: dict[str, Any]) -> dict[str, dict[str, Any]]:
    before = answers["before"]
    cells = {
        name: cell for name, cell in PREDICTED["movements"].items() if not cell["overheads"]
    }
    memory, other = {}, {}
    for name, cell in cells.items():
        predicted = cell["started_finished_completed_ps"]
        at_memory_rate = predicted["write"][1] - predicted["write"][0]
        found = durations(before["movements"][name])
        memory[name] = set(found.values()) == {at_memory_rate}
        other[name] = all(found[key] != value for key, value in durations(predicted).items())
    return {
        "K1": verdict(
            {
                "every movement takes the memory time": all(memory.values()),
                "none takes the predicted time": all(other.values()),
            },
            movements=len(cells) * len(MOVEMENTS),
        ),
        "K2": verdict(
            {
                "the reducer refuses the known defect": None
                not in before["known_defect"].values(),
                "a swap without a pool takes no time": before["swap_without_pool"]
                == {"message": None, "takes_ps": 0},
            },
            messages=before["known_defect"],
        ),
    }


# The whole study


def evaluate(root: Path) -> dict[str, Any]:
    root.mkdir(parents=True)
    freeze = freeze_guard()
    baseline = code_before(root / "code-before")
    answers = run_programs(root)
    groups = {
        "fatal_guards": {"G1": freeze, "G2": locked_files_guard(), "G3": baseline},
        "families": families(root, answers),
        "controls": controls(answers),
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
    now = answers["now"]
    return {
        "schema": SCHEMA,
        "study_id": EXPECTED["study_id"],
        "tasks": EXPECTED["tasks"],
        "calibration_claim": False,
        "status": status,
        "summary": summary,
        **groups,
        "observed": {
            "movement_ps": {
                name: durations(rows)
                for name, rows in now["movements"].items()
                if not PREDICTED["movements"][name]["overheads"]
            },
            "movement_before_ps": {
                name: durations(answers["before"]["movements"][name])["to-host"]
                for name in now["movements"]
                if not PREDICTED["movements"][name]["overheads"]
            },
            "handoff": now["handoff"],
            "restore": now["restore"],
            "offload": now["offload"],
        },
        "provenance": {"python": platform.python_version()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, required=True, help="a new folder outside")
    parser.add_argument("--check", action="store_true", help="compare with results.json")
    arguments = parser.parse_args()
    # the same types that a file gives back
    result = json.loads(
        json.dumps(evaluate(arguments.output_root.resolve()), sort_keys=True)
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
