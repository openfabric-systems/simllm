"""Run or check the study of VLLM-3, VLLM-5, VLLM-7 and VLLM-9.

    python run_study.py --output-root DIR [--without-vllm] [--check]

It needs the network simulator and the trace converter built from the pinned
submodule (``SIMLLM_HTSIM_RNIC`` and ``SIMLLM_TXT2BIN``) and, for the real-engine
lane, an interpreter with the pinned vLLM. The lanes run side by side. The
256-step trace takes a quarter of an hour or more, because the time of the
simulator grows with the square of the number of messages; everything else is
done in half a minute.

``--check`` runs everything again and compares with the tracked ``results.json``,
except for ``provenance``, which describes the machine.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from collections import defaultdict
from fractions import Fraction
from itertools import pairwise, product
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # before Python 3.11
    import tomli as tomllib

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from simllm.adapters.vllm import virtual_stats
from simllm.backends.htsim_rnic import find_htsim_rnic
from simllm.goal import find_txt2bin

SCHEMA = "simllm-vllm-adapter-completeness-results-v1"
FREEZE_COMMIT = "7c09df6c85932a766cbfacd9f79fe359440b6740"
FREEZE_LF_SHA256 = {
    "expectations.json": "e90c1929f6dd4f3e8425ba19e408d9cae1bd0d9e8e3becbd991aece743a1720b",
    "expectations.md": "07ee8e15ce3c22bb48caa70fd16beed0a9c88914068cc2a48b40389faf8612b2",
}
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
WIDTHS = (2, 4, 8)
BUDGETS = tuple(EXPECTED["workload"]["token_budgets"])
#: pipeline stages, version of vLLM's model runner and seed of each observation
OBSERVATIONS = ((1, 2, 1), (1, 1, 2), (2, 2, 3), (2, 1, 4))


def verdict(checks: dict[str, bool], **observed: Any) -> dict[str, Any]:
    return {"passed": bool(checks) and all(checks.values()), "checks": checks, **observed}


def lf_sha256(content: bytes) -> str:
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def git(*args: str, cwd: Path = REPOSITORY) -> bytes:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True).stdout


def git_text(*args: str, cwd: Path = REPOSITORY) -> str:
    return git(*args, cwd=cwd).decode().strip()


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
            and all(name.startswith(f"{folder}/") for name in touched),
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


def entry_points() -> dict[str, dict[str, str]]:
    project = tomllib.loads((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))
    return project["project"]["entry-points"]


def pinned_builds_guard() -> tuple[dict[str, Any], dict[str, str]]:
    """Whether both native tools were built from the commit of the submodule."""

    pin = git_text("rev-parse", "HEAD:third_party/htsim")
    checks, digests = {}, {}
    for name, binary in (("htsim_rnic", find_htsim_rnic()), ("txt2bin", find_txt2bin())):
        if binary is None:
            raise SystemExit(f"{name} is missing; set SIMLLM_{name.upper()}")
        digests[name] = hashlib.sha256(binary.read_bytes()).hexdigest()
        caches = [folder / "CMakeCache.txt" for folder in binary.resolve().parents]
        source = next(
            (
                re.search(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$", cache.read_text(), re.MULTILINE)[1]
                for cache in caches
                if cache.is_file()
            ),
            None,
        )
        checks[f"{name}_built_from_the_pin"] = (
            source is not None
            and git_text("rev-parse", "HEAD", cwd=Path(source)) == pin
            and not git_text("status", "--porcelain", "--untracked-files=no", cwd=Path(source))
        )
    return verdict(checks, htsim_commit=pin), digests


# Lanes


def adapter_before(folder: Path) -> Path:
    """The packages of the freeze commit, with the stand-in engine of this tree."""

    with tarfile.open(fileobj=io.BytesIO(git("archive", FREEZE_COMMIT, "simllm"))) as archive:
        archive.extractall(folder)
    package = Path("simllm/adapters")
    if (folder / package / "vllm/virtual_stats.py").exists():
        raise RuntimeError("the freeze commit already has the feature")
    shutil.copytree(REPOSITORY / package / "vllm_standin", folder / package / "vllm_standin")
    return folder


def package_metadata(folder: Path) -> Path:
    """The entry points of this tree, to be found ahead of an older installation."""

    info = folder / "simllm-0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: simllm\nVersion: 0\n", encoding="utf-8"
    )
    (info / "entry_points.txt").write_text(
        "".join(
            f"[{group}]\n" + "".join(f"{name} = {value}\n" for name, value in entries.items())
            for group, entries in entry_points().items()
        ),
        encoding="utf-8",
    )
    return folder


def run_lanes(root: Path, with_vllm: bool) -> dict[str, dict[str, Any]]:
    """Start every lane at once, wait for all, and return what they answered."""

    clean = {k: v for k, v in os.environ.items() if not k.startswith(("SIMLLM_VLLM_", "VLLM_"))}
    commands: dict[str, tuple[list[str], dict[str, str]]] = {
        lane: (["lanes.py", lane, str(root / lane)], {})
        for lane in ("engine", "trace", "long-trace")
    }
    before = adapter_before(root / "code-before")
    for name, code in (("off-path-before", before), ("off-path-now", REPOSITORY)):
        commands[name] = (["off_path.py", str(code), str(root / name)], {})
    if with_vllm:
        quiet = {"VLLM_LOGGING_LEVEL": "ERROR", "VLLM_NO_USAGE_STATS": "1"}
        single = {**quiet, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
        for lane, settings in (("types", quiet), ("in-process", single)):
            commands[lane] = (["pinned_vllm.py", lane, str(root / lane)], settings)
        metadata = package_metadata(root / "metadata")
        commands["asynchronous"] = (
            ["pinned_vllm.py", "asynchronous", str(root / "asynchronous")],
            {
                **quiet,
                "PYTHONPATH": os.pathsep.join(map(str, (metadata, REPOSITORY))),
                virtual_stats.VIRTUAL_STATS_ENV: str(root / "asynchronous.statistics"),
                virtual_stats.STEP_RECORDS_ENV: str(root / "asynchronous.records"),
                virtual_stats.STEP_RESULTS_ENV: str(root / "asynchronous.results"),
            },
        )
        for stages, runner, seed in OBSERVATIONS:
            name = f"schedules-{stages}-{runner}-{seed}"
            commands[name] = (
                ["pinned_vllm.py", "schedules", str(root / name)],
                {**single, "VLLM_USE_V2_MODEL_RUNNER": str(runner - 1)},
            )

    processes = {}
    for name, ((script, *arguments), settings) in commands.items():
        with open(root / f"{name}.log", "wb") as log:
            processes[name] = subprocess.Popen(
                [sys.executable, str(STUDY / script), *arguments],
                env={**clean, **settings},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    failed = [name for name, process in processes.items() if process.wait()]
    if failed:
        logs = "\n".join(
            (root / f"{name}.log").read_text(encoding="utf-8", errors="replace")[-2000:]
            for name in failed
        )
        raise SystemExit(f"void: these lanes did not finish: {', '.join(failed)}\n{logs}")
    return {
        name: json.loads((root / name / "answer.json").read_text(encoding="utf-8"))
        for name in commands
        if not name.startswith("off-path")
    }


def same_files(one: Path, other: Path) -> bool:
    names = sorted(path.name for path in one.iterdir())
    return (
        bool(names)
        and names == sorted(path.name for path in other.iterdir())
        and all((one / name).read_bytes() == (other / name).read_bytes() for name in names)
    )


# Directions


def rises(values: Any) -> bool:
    return all(before < after for before, after in pairwise(values))


def relations(families: dict[str, Any]) -> dict[str, Any]:
    cells = {
        (cell["tp"], cell["rate_gbps"], cell["profile"]): cell for cell in families["T1"]["cells"]
    }
    completed = {key: cell["completed_ps"][-1] for key, cell in cells.items()}
    network_share = {
        key: 1 - Fraction(cell["compute_ps"], completed[key]) for key, cell in cells.items()
    }
    requests = families["S1"]["requests"]
    rates, profiles = (100, 400), ("rnic-nn-fluid", "rnic-nn")
    networks = list(product(rates, profiles))
    low, high = map(Fraction, EXPECTED["split_prompt_ttft_factor_bounds"])
    factors = {
        width: Fraction(
            requests[f"tp{width}-budget32"]["req-0"]["ttft_ps"],
            requests[f"tp{width}-budget128"]["req-0"]["ttft_ps"],
        )
        for width in WIDTHS
    }
    splits = defaultdict(list)
    for split in sorted(families["M3"]["decode_step"], key=lambda one: -one["gpus_per_node"]):
        splits[split["tp"]].append((split["fabric_bytes"], split["nvlink_bytes"]))
    pipeline = families["H3"]["observed"]
    return {
        "B1": verdict(
            {
                f"tp{width}-{profile}": completed[width, 400, profile]
                < completed[width, 100, profile]
                for width, profile in product(WIDTHS, profiles)
            }
        ),
        "B2": verdict(
            {
                f"tp{width}-{rate}g": completed[width, rate, "rnic-nn"]
                > completed[width, rate, "rnic-nn-fluid"]
                for width, rate in product(WIDTHS, rates)
            }
        ),
        "B3": verdict(
            {
                f"{rate}g-{profile}": rises(network_share[w, rate, profile] for w in WIDTHS)
                for rate, profile in networks
            },
            network_share_percent={
                f"{rate}g-{profile}": [
                    round(100 * float(network_share[width, rate, profile]), 2) for width in WIDTHS
                ]
                for rate, profile in networks
            },
        ),
        "B4": verdict(
            {
                f"budget{budget}-{name}-{figure}": rises(
                    -Fraction(requests[f"tp{width}-budget{budget}"][name][figure])
                    for width in WIDTHS
                )
                for budget, figure in product(BUDGETS, ("ttft_ps", "tpot_ps"))
                for name in requests[f"tp2-budget{budget}"]
            }
        ),
        "B5": verdict(
            {f"tp{width}": low <= factor <= high for width, factor in factors.items()},
            factor={f"tp{width}": round(float(factor), 5) for width, factor in factors.items()},
        ),
        "B6": verdict(
            {
                "two_stages_overlap": pipeline["budget32"]["early_releases"] > 0,
                "one_stage_does_not": families["H2"]["early_releases"] == 0,
            }
        ),
        "B7": verdict(
            {
                f"tp{width}": all(a[0] <= b[0] and sum(a) == sum(b) for a, b in pairwise(ordered))
                for width, ordered in splits.items()
            }
        ),
    }


# The whole study


def evaluate(root: Path, with_vllm: bool) -> dict[str, Any]:
    root.mkdir(parents=True)
    freeze, (builds, digests) = freeze_guard(), pinned_builds_guard()
    guards = {
        "G1": freeze,
        "G2": locked_files_guard(),
        "G4": verdict({"no_static_entry": "vllm.stat_logger_plugins" not in entry_points()}),
        "G5": builds,
    }
    answers = run_lanes(root, with_vllm)
    mandatory = [answers[lane] for lane in ("engine", "trace", "long-trace")]
    guards["G3"] = verdict(
        {
            f"{lane}-{name}": holds
            for lane in ("engine", "trace", "long-trace")
            for name, holds in answers[lane]["isolation"]["checks"].items()
        }
    )
    families = {name: found for lane in mandatory for name, found in lane["families"].items()}
    families["S6"] = verdict(
        {
            **families["S6"]["checks"],
            "same_files_as_the_adapter_before": same_files(
                root / "off-path-before", root / "off-path-now"
            ),
        }
    )
    observations = {}
    if with_vllm:
        families["H5"] = answers["types"]
        families["S7"] = verdict(
            {
                f"{lane}-{name}": holds
                for lane in ("in-process", "asynchronous")
                for name, holds in answers[lane]["checks"].items()
            },
            requests=answers["in-process"]["requests"],
        )
        observations = {
            name: answer for name, answer in answers.items() if name.startswith("schedules-")
        }
    bounds = [bound for lane in mandatory for bound in lane.get("bounds", ())]
    result = {
        "schema": SCHEMA,
        "study_id": EXPECTED["study_id"],
        "tasks": EXPECTED["tasks"],
        "calibration_claim": False,
        "fatal_guards": guards,
        "families": families,
        "bounds": verdict({bound["trace"]: bound["inside"] for bound in bounds}, traces=bounds),
        "behavioral_relations": relations(families),
        "refusal_controls": {
            name: found for lane in mandatory for name, found in lane["refusal_controls"].items()
        },
        "unregistered_observations": observations,
        "provenance": {
            "native_sha256": digests,
            "python": platform.python_version(),
            "vllm": importlib.metadata.version("vllm") if with_vllm else None,
        },
    }
    result["summary"] = {
        name: f"{sum(one['passed'] for one in group.values())}/{len(group)}"
        for name, group in result.items()
        if name in ("fatal_guards", "families", "behavioral_relations", "refusal_controls")
    } | {"bounds": f"{sum(bound['inside'] for bound in bounds)}/{len(bounds)}"}
    scored = [*families.values(), result["bounds"]]
    scored += [*result["behavioral_relations"].values(), *result["refusal_controls"].values()]
    if not all(guard["passed"] for guard in guards.values()):
        result["status"] = "VOID"
    elif not all(one["passed"] for one in scored):
        result["status"] = "FAIL"
    else:
        result["status"] = "PASS" if with_vllm else "PASS without the real-engine lane"
    return result


def failures(value: Any, path: str = "") -> list[str]:
    if not isinstance(value, dict):
        return []
    found = [f"{path}{name}" for name, holds in value.get("checks", {}).items() if not holds]
    return found + [
        line for name, entry in value.items() for line in failures(entry, f"{path}{name}.")
    ]


def compared(result: dict[str, Any], with_vllm: bool) -> dict[str, Any]:
    """What a second run has to repeat."""

    kept = {name: value for name, value in result.items() if name != "provenance"}
    if not with_vllm:
        for name in ("status", "summary", "unregistered_observations"):
            del kept[name]
        kept["families"] = {
            name: value for name, value in kept["families"].items() if name not in ("H5", "S7")
        }
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, required=True, help="a new folder outside")
    parser.add_argument("--without-vllm", action="store_true", help="skip the real-engine lane")
    parser.add_argument("--check", action="store_true", help="compare with results.json")
    arguments = parser.parse_args()
    with_vllm = not arguments.without_vllm
    result = evaluate(arguments.output_root.resolve(), with_vllm)
    # the same types that a file gives back
    result = json.loads(json.dumps(result, sort_keys=True))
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
        if compared(result, with_vllm) != compared(tracked, with_vllm):
            raise SystemExit("this run differs from the tracked results.json")
        print("CHECK_OK")


if __name__ == "__main__":
    main()
