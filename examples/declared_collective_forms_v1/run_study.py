"""Run or check the study of TRAF-5, TRAF-6 and TRAF-40.

    python run_study.py --output-root DIR [--without-vllm] [--check]

It needs the network simulator and the trace converter built from the pinned
submodule (``SIMLLM_HTSIM_RNIC`` and ``SIMLLM_TXT2BIN``) and, for the real-engine
lane, an interpreter with the pinned vLLM. The lanes run side by side.

``--check`` runs everything again and compares with the tracked ``results.json``,
except for ``provenance``, which describes the machine.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
from fractions import Fraction
from itertools import product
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

SCHEMA = "simllm-declared-collective-forms-results-v1"
FREEZE_COMMIT = "a02f4d87869302c6a56bfca39ef7badd029aee8b"
FREEZE_LF_SHA256 = {
    "expectations.json": "de57c5963749803f2eb007d623ca14c1fa1591843271aaa4648c53ed120dfde3",
    "expectations.md": "717a6185369afcef5be67dfa9b637877405fdc74e2a280e1fd802c03692ee881",
}
WORKLOAD = EXPECTED["workload"]
RATES, PROFILES = tuple(map(str, WORKLOAD["rates_gbps"])), WORKLOAD["profiles"]
COMPUTE_PS = 1000 * WORKLOAD["num_layers"] * WORKLOAD["layer_calc_ns"]
LANES = ("steps", "sinks", "trace", "adapter")
OFF_PATH = ("off-path-before", "off-path-now")
#: what ``off_path.py`` writes, by the first part of the file name
OFF_PATH_PARTS = ("renders", "graphs", "sinks", "adapter_streams")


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


# Lanes


def code_before(folder: Path) -> Path:
    """The packages of the freeze commit."""

    with tarfile.open(fileobj=io.BytesIO(git("archive", FREEZE_COMMIT, "simllm"))) as archive:
        archive.extractall(folder)
    if (folder / "simllm/traffic/collective_form.py").exists():
        raise RuntimeError("the freeze commit already has the feature")
    return folder


def run_lanes(root: Path, with_vllm: bool) -> dict[str, dict[str, Any]]:
    """Start every lane at once, wait for all, and return what they answered."""

    clean = {k: v for k, v in os.environ.items() if not k.startswith(("SIMLLM_VLLM_", "VLLM_"))}
    commands = {lane: ["lanes.py", lane] for lane in LANES}
    for lane, code in zip(OFF_PATH, (code_before(root / "code-before"), REPOSITORY), strict=True):
        commands[lane] = ["off_path.py", str(code)]
    if with_vllm:
        commands["source"] = ["pinned_vllm.py", "source"]
        clean |= {"VLLM_LOGGING_LEVEL": "ERROR", "VLLM_NO_USAGE_STATS": "1"}
    processes = {}
    for name, (script, argument) in commands.items():
        with open(root / f"{name}.log", "wb") as log:
            processes[name] = subprocess.Popen(
                [sys.executable, str(STUDY / script), argument, str(root / name)],
                env=clean,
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
    }


def off_path_unchanged(before: Path, now: Path) -> dict[str, Any]:
    """Family O1: the same files with the same bytes from both versions of the code."""

    def contents(folder: Path, part: str) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in folder.glob(f"{part}-*.txt")}

    files = {part: (contents(before, part), contents(now, part)) for part in OFF_PATH_PARTS}
    return verdict(
        {part: bool(old) and old == new for part, (old, new) in files.items()},
        files={part: len(old) for part, (old, _) in files.items()},
    )


# Directions


def relations(families: dict[str, Any]) -> dict[str, Any]:
    forms = {
        f"tp{cell['tp']}-dp{cell['dp']}-{cell['sequence_parallelism']}": cell
        for cell in EXPECTED["all_gather_forms"]
    }
    norms = {f"norms-tp{cell['tp']}-{cell['tokens']}": cell for cell in EXPECTED["norm_region"]}
    completed = families["E1"]["completed_ps"] | families["N2"]["completed_ps"]
    reduced = families["N2"]["reduced_ps"]
    blocks = families["E4"]["blocks_on_nodes"]
    exchanged = families["E6"]["completed_ps"]
    dispatched = families["E6"]["dispatched_bytes_by_engines"]

    # the shapes in which all three forms exist, by the name of the form without splitting
    shapes = {
        name: (
            cell["tp"],
            cell["dp"],
            *(
                f"tp{cell['tp']}-dp{cell['dp']}-{kind}"
                for kind in ("decoder-layer", "expert-block")
            ),
        )
        for name, cell in forms.items()
        if cell["tp"] > 1 and cell["sequence_parallelism"] == "none"
    }

    by_rate = {
        f"{name}-{profile}": [rates[rate][profile] for rate in RATES]
        for name, rates in completed.items()
        for profile in PROFILES
    }
    by_rate |= {
        f"{name}-blocks-on-nodes": [found["completed_ps"][rate] for rate in RATES]
        for name, found in blocks.items()
    }
    by_rate |= {
        f"{name}-{exchange}": [rates[rate] for rate in RATES]
        for name, exchanges in exchanged.items()
        for exchange, rates in exchanges.items()
    }

    sent_factor, more_bytes = {}, {}
    for name, (width, engines, *others) in shapes.items():
        wanted = Fraction(width * width * (engines - 1), width * engines - 1)
        sent_factor[name] = str(wanted)
        for other in others:
            more_bytes[f"{name}-against-{other}-bytes"] = wanted == Fraction(
                blocks[name]["fabric_bytes"], blocks[other]["fabric_bytes"]
            )
            for rate in RATES:
                more_bytes[f"{name}-against-{other}-{rate}g"] = (
                    blocks[name]["completed_ps"][rate] < blocks[other]["completed_ps"][rate]
                )

    vector = WORKLOAD["hidden_size"] * WORKLOAD["dtype_bytes"]
    beside_vector = Fraction(vector + WORKLOAD["routing_bytes_per_token"], vector)
    byte_factor = {engines: Fraction(*sent) for engines, sent in dispatched.items()}
    more_than = {"16": Fraction(19, 10), "32": Fraction(39, 10)}

    padding = {}
    for name, cell in norms.items():
        whole = cell["tokens"] % cell["tp"] == 0
        for rate, profile in product(RATES, PROFILES):
            split, plain = completed[name][rate][profile], reduced[name][rate][profile]
            padding[f"{name}-{rate}g-{profile}"] = split == plain if whole else split > plain

    def network_factor(engines: int, tokens: int) -> Fraction:
        ring, pairwise = (
            exchanged[f"dp{engines}-tokens{tokens}"][exchange]["400"] - COMPUTE_PS
            for exchange in ("all_gather_reduce_scatter_ps", "all_to_all_ps")
        )
        return Fraction(ring, pairwise)

    one_token = {engines: network_factor(engines, 1) for engines in (4, 8)}
    full_step = {engines: network_factor(engines, 512) for engines in (4, 8)}
    return {
        "B1": verdict({name: fast < slow for name, (slow, fast) in by_rate.items()}),
        "B2": verdict(
            {
                f"{name}-{rate}g": rates[rate]["rnic-nn"] > rates[rate]["rnic-nn-fluid"]
                for name, rates in completed.items()
                for rate in RATES
            }
        ),
        "B3": verdict(
            {
                f"{name}-{rate}g-{profile}": completed[name][rate][profile]
                < completed[layer][rate][profile]
                < completed[block][rate][profile]
                for name, (_, _, layer, block) in shapes.items()
                for rate, profile in product(RATES, PROFILES)
            }
        ),
        "B4": verdict(more_bytes, bytes_between_nodes_factor=sent_factor),
        "B5": verdict(
            {
                f"dp{engines}": factor > more_than[engines]
                if engines in more_than
                else factor == beside_vector
                for engines, factor in byte_factor.items()
            },
            dispatched_bytes_factor={
                engines: round(float(factor), 4) for engines, factor in byte_factor.items()
            },
        ),
        "B6": verdict(padding),
        "B7": verdict(
            {
                "one-token-dp4": round(float(one_token[4]), 1) == 2.6,
                "one-token-dp8": round(float(one_token[8]), 1) == 4.8,
                **{
                    f"512-tokens-dp{engines}": abs(f - 1) < 0.03 for engines, f in full_step.items()
                },
            },
            network_time_factor={
                f"dp{engines}-tokens{tokens}": round(float(factor), 4)
                for tokens, factors in ((1, one_token), (512, full_step))
                for engines, factor in factors.items()
            },
        ),
    }


# The whole study


def evaluate(root: Path, with_vllm: bool) -> dict[str, Any]:
    root.mkdir(parents=True)
    freeze, (builds, digests) = freeze_guard(), pinned_builds_guard()
    answers = run_lanes(root, with_vllm)
    guards = {
        "G1": freeze,
        "G2": locked_files_guard(),
        "G3": verdict(
            {
                f"{lane}-{name}": holds
                for lane in (*LANES, *OFF_PATH)
                for name, holds in answers[lane]["isolation"]["checks"].items()
            }
        ),
        "G4": builds,
    }
    families = {name: found for lane in LANES for name, found in answers[lane]["families"].items()}
    families["O1"] = off_path_unchanged(*(root / lane for lane in OFF_PATH))
    if with_vllm:
        families["V3"] = answers["source"]
    refusals = {
        name: found for lane in LANES for name, found in answers[lane]["refusal_controls"].items()
    }
    result = {
        "schema": SCHEMA,
        "study_id": EXPECTED["study_id"],
        "tasks": EXPECTED["tasks"],
        "calibration_claim": False,
        "fatal_guards": guards,
        "families": families,
        "behavioral_relations": relations(families),
        "refusal_controls": refusals,
        "provenance": {
            "native_sha256": digests,
            "python": platform.python_version(),
            "vllm": importlib.metadata.version("vllm") if with_vllm else None,
        },
    }
    groups = {
        name: result[name]
        for name in ("fatal_guards", "families", "behavioral_relations", "refusal_controls")
    }
    result["summary"] = {
        name: f"{sum(one['passed'] for one in group.values())}/{len(group)}"
        for name, group in groups.items()
    }
    if not all(guard["passed"] for guard in guards.values()):
        result["status"] = "VOID"
    elif not all(one["passed"] for group in groups.values() for one in group.values()):
        result["status"] = "FAIL"
    else:
        result["status"] = "PASS" if with_vllm else "PASS without the real-engine lane"
    return result


def compared(result: dict[str, Any], with_vllm: bool) -> dict[str, Any]:
    """What a second run has to repeat."""

    kept = {name: value for name, value in result.items() if name != "provenance"}
    if not with_vllm:
        for name in ("status", "summary"):
            del kept[name]
        kept["families"] = {name: one for name, one in kept["families"].items() if name != "V3"}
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
